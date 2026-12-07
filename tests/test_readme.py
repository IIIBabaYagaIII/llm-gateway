"""The README example output is produced by the code, not written by hand."""

import json
import re
from pathlib import Path

from helpers import Fake, ask, stack, sync

README = (Path(__file__).resolve().parent.parent / "README.md").read_text(encoding="utf-8")


def readme_json_block() -> dict:
    block = re.search(r"```json\n(.*?)\n```", README, re.S)
    assert block, "README has no json example"
    return json.loads(block.group(1))


@sync
async def test_readme_example_body_matches_real_output():
    fake = Fake("llama-cpp")
    tiers = {"local": {"upstreams": [{"name": "llama-cpp", "model": "local-model"}]}}
    async with stack({"llama-cpp": fake}, tiers) as client:
        resp = await ask(client, "local")
        assert resp.status == 200
        assert await resp.json() == readme_json_block()
        assert resp.headers["X-Gateway-Tier"] == "local"
        assert resp.headers["X-Gateway-Upstream"] == "llama-cpp"
        assert resp.headers["X-Gateway-Attempts"] == "1"


def test_readme_mentions_only_existing_endpoints_and_files():
    root = Path(__file__).resolve().parent.parent
    src = root / "src" / "llm_gateway"
    assert (root / "config.example.yaml").exists()
    for endpoint in ("/v1/chat/completions", "/v1/models", "/health"):
        assert endpoint in README
    for module in ("config.py", "routing.py", "gpu.py", "secrets_filter.py", "limits.py", "upstream.py", "server.py", "journal.py"):
        assert module in README
        assert (src / module).exists()


@sync
async def test_readme_documented_features_match_error_codes_and_auto_model():
    assert "gpu_busy" in README
    assert "secret_detected" in README
    assert "X-Gateway-Tier" in README
    loc, cld = Fake("loc"), Fake("cld")
    tiers = {
        "local": {"local": True, "upstreams": [{"name": "loc"}]},
        "cloud": {"upstreams": [{"name": "cld"}]},
    }

    async def busy_runner():
        return 0, "1, other_app, 1024\n", ""

    async with stack(
        {"loc": loc, "cld": cld},
        tiers,
        gpu_runner=busy_runner,
        routing={"default_tier": "local", "code_tier": "cloud"},
        gpu={"on_busy": "reject"},
        secrets_filter={"on_match": "reject"},
    ) as client:
        models = await (await client.get("/v1/models")).json()
        assert "auto" in [m["id"] for m in models["data"]]

        # GPU busy -> 503 gpu_busy
        r_gpu = await ask(client, "local")
        assert r_gpu.status == 503
        assert (await r_gpu.json())["error"]["code"] == "gpu_busy"

        # Auto code prompt with synthetic key -> 400 secret_detected
        r_sec = await client.post(
            "/v1/chat/completions",
            json={
                "model": "auto",
                "messages": [{"role": "user", "content": "def f(): return 'sk-test-000000000000000000000000'"}],
            },
        )
        assert r_sec.status == 400
        assert (await r_sec.json())["error"]["code"] == "secret_detected"

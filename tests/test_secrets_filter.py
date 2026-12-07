import pytest
from helpers import Fake, read_journal, stack, sync

from llm_gateway.secrets_filter import matched_kinds, scan_payload


def _tiers():
    return {
        "local": {"local": True, "fallback": "cloud", "upstreams": [{"name": "loc"}]},
        "cloud": {"upstreams": [{"name": "cld"}]},
    }


@pytest.mark.parametrize(
    "sample, expected_kind",
    [
        ("sk-test-000000000000000000000000", "openai_api_key"),
        ("sk-ant-test-000000000000000000000000", "anthropic_api_key"),
        ("ghp_000000000000000000000000000000000000", "github_token"),
        ("AKIA0000000000000000", "aws_access_key"),
        ("AIza00000000000000000000000000000000000", "google_api_key"),
        ("xoxb-000000000000-000000000000", "slack_token"),
        ("-----BEGIN RSA PRIVATE KEY-----\nTESTONLY\n-----END RSA PRIVATE KEY-----", "private_key"),
        ("Authorization: Bearer test_00000000000000000000", "bearer_token"),
    ],
)
def test_scan_payload_detects_supported_patterns(sample, expected_kind):
    payload = {"messages": [{"role": "user", "content": f"check {sample}"}]}
    matches = scan_payload(payload)
    assert matched_kinds(matches) == [expected_kind]


def test_scan_payload_ignores_plain_text_and_base64_attachments():
    b64_blob = "A" * 64 + "=="
    payload = {
        "messages": [
            {
                "role": "user",
                "content": [
                    {"type": "text", "text": "describe this image"},
                    {"type": "image_url", "image_url": {"url": f"data:image/png;base64,{b64_blob}"}},
                    {"type": "file", "file_data": b64_blob},
                ],
            }
        ]
    }
    assert scan_payload(payload) == []


def test_scan_payload_redacts_secret_like_dict_keys_in_path():
    fake_key = "sk-test-000000000000000000000000"
    matches = scan_payload({"extra": {fake_key: "value"}})
    assert len(matches) == 1
    assert matches[0].kind == "openai_api_key"
    assert matches[0].path == "extra.<redacted>"
    assert fake_key not in matches[0].path


@sync
async def test_secrets_filter_reject_blocks_cloud_and_journals_only_kinds(tmp_path):
    journal_path = tmp_path / "journal.jsonl"
    fake_secret = "sk-test-000000000000000000000000"
    loc, cld = Fake("loc"), Fake("cld")
    async with stack(
        {"loc": loc, "cld": cld},
        _tiers(),
        secrets_filter={"on_match": "reject"},
        journal={"path": str(journal_path), "include_prompts": True},
    ) as client:
        resp = await client.post(
            "/v1/chat/completions",
            json={"model": "cloud", "messages": [{"role": "user", "content": f"key is {fake_secret}"}]},
        )
        assert resp.status == 400
        err = (await resp.json())["error"]
        assert err["code"] == "secret_detected"
        assert "openai_api_key" in err["message"]
        assert fake_secret not in err["message"]
        assert cld.hits == 0

    raw = journal_path.read_text(encoding="utf-8")
    assert fake_secret not in raw
    (rec,) = read_journal(journal_path)
    assert rec["status"] == 400
    assert rec["secret_kinds"] == ["openai_api_key"]
    assert rec["secret_action"] == "rejected"
    assert "messages" not in rec


@sync
async def test_secrets_filter_redirect_to_local_blocks_cloud_and_journals_only_kinds(tmp_path):
    journal_path = tmp_path / "journal.jsonl"
    fake_secret = "ghp_000000000000000000000000000000000000"
    loc, cld = Fake("loc"), Fake("cld")
    async with stack(
        {"loc": loc, "cld": cld},
        _tiers(),
        secrets_filter={"on_match": "local", "local_tier": "local"},
        journal={"path": str(journal_path), "include_prompts": True},
    ) as client:
        resp = await client.post(
            "/v1/chat/completions",
            json={"model": "cloud", "messages": [{"role": "user", "content": f"token {fake_secret}"}]},
        )
        assert resp.status == 200
        assert resp.headers["X-Gateway-Tier"] == "local"
        assert loc.hits == 1
        assert cld.hits == 0

    raw = journal_path.read_text(encoding="utf-8")
    assert fake_secret not in raw
    (rec,) = read_journal(journal_path)
    assert rec["secret_kinds"] == ["github_token"]
    assert rec["secret_action"] == "redirected_local"


@sync
async def test_secret_blocks_cloud_fallback_on_local_failure_and_gpu_busy():
    fake_secret = "AKIA0000000000000000"

    # 1. Local fails 500 -> must NOT fall back to cloud tier
    loc, cld = Fake("loc", mode="500"), Fake("cld")
    async with stack(
        {"loc": loc, "cld": cld},
        _tiers(),
        secrets_filter={"on_match": "reject"},
    ) as client:
        resp = await client.post(
            "/v1/chat/completions",
            json={"model": "local", "messages": [{"role": "user", "content": fake_secret}]},
        )
        assert resp.status == 502
        assert loc.hits == 1
        assert cld.hits == 0

    # 2. Local GPU busy with on_busy=fallback -> must NOT fall back to cloud tier
    loc2, cld2 = Fake("loc"), Fake("cld")

    async def busy_runner():
        return 0, "88, other-job, 4096\n", ""

    async with stack(
        {"loc": loc2, "cld": cld2},
        _tiers(),
        gpu_runner=busy_runner,
        gpu={"on_busy": "fallback", "fallback_tier": "cloud"},
        secrets_filter={"on_match": "local", "local_tier": "local"},
    ) as client:
        resp = await client.post(
            "/v1/chat/completions",
            json={"model": "cloud", "messages": [{"role": "user", "content": fake_secret}]},
        )
        assert resp.status == 503
        assert (await resp.json())["error"]["code"] == "gpu_busy"
        assert loc2.hits == 0
        assert cld2.hits == 0


@sync
async def test_auto_routing_with_secret_never_sends_to_cloud_tier():
    fake_secret = "sk-test-000000000000000000000000"
    loc, cld = Fake("loc"), Fake("cld")
    async with stack(
        {"loc": loc, "cld": cld},
        _tiers(),
        routing={"default_tier": "local", "code_tier": "cloud"},
        secrets_filter={"on_match": "local", "local_tier": "local"},
    ) as client:
        resp = await client.post(
            "/v1/chat/completions",
            json={"model": "auto", "messages": [{"role": "user", "content": f"def f(): return '{fake_secret}'"}]},
        )
        assert resp.status == 200
        assert resp.headers["X-Gateway-Tier"] == "local"
        assert loc.hits == 1
        assert cld.hits == 0

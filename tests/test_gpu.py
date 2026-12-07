import asyncio

from helpers import Fake, FakeClock, ask, read_journal, stack, sync


def _tiers():
    return {
        "local": {"local": True, "fallback": "cloud", "upstreams": [{"name": "loc"}]},
        "cloud": {"upstreams": [{"name": "cld"}]},
    }


@sync
async def test_gpu_busy_with_foreign_process_returns_503_and_retry_after(tmp_path):
    journal_path = tmp_path / "journal.jsonl"
    loc, cld = Fake("loc"), Fake("cld")

    async def runner():
        return 0, "421, blender.exe, 2400\n", ""

    async with stack(
        {"loc": loc, "cld": cld},
        _tiers(),
        gpu_runner=runner,
        gpu={"on_busy": "reject", "cache_s": 5, "allowed_processes": ["llama-server"]},
        journal={"path": str(journal_path)},
    ) as client:
        resp = await ask(client, "local")
        assert resp.status == 503
        assert resp.headers["Retry-After"] == "5"
        err = (await resp.json())["error"]
        assert err["code"] == "gpu_busy"
        assert "blender.exe" in err["message"]
        assert loc.hits == 0
        assert cld.hits == 0

        health = await (await client.get("/health")).json()
        assert health["gpu"] == {"available": True, "busy": True, "foreign_processes": ["blender.exe"]}

    (rec,) = read_journal(journal_path)
    assert rec["status"] == 503
    assert rec["gpu_busy"] is True
    assert rec["foreign_processes"] == ["blender.exe"]


@sync
async def test_gpu_busy_can_fallback_to_cloud_tier():
    loc, cld = Fake("loc"), Fake("cld")

    async def runner():
        return 0, "101, python3, 4096\n", ""

    async with stack(
        {"loc": loc, "cld": cld},
        _tiers(),
        gpu_runner=runner,
        gpu={"on_busy": "fallback", "fallback_tier": "cloud", "allowed_processes": ["llama-server"]},
    ) as client:
        resp = await ask(client, "local")
        assert resp.status == 200
        assert resp.headers["X-Gateway-Tier"] == "cloud"
        assert resp.headers["X-Gateway-Upstream"] == "cld"
        assert loc.hits == 0
        assert cld.hits == 1


@sync
async def test_gpu_allowed_processes_and_min_memory_do_not_block():
    loc, cld = Fake("loc"), Fake("cld")

    async def runner():
        return 0, "\n".join([
            "10, llama-server.exe, 8000",
            "11, /usr/bin/ollama, 4000",
            "12, desktop-compositor, 120",
        ]), ""

    async with stack(
        {"loc": loc, "cld": cld},
        _tiers(),
        gpu_runner=runner,
        gpu={
            "on_busy": "reject",
            "min_memory_mb": 500,
            "allowed_processes": ["llama-server", "ollama"],
        },
    ) as client:
        resp = await ask(client, "local")
        assert resp.status == 200
        assert resp.headers["X-Gateway-Tier"] == "local"
        assert loc.hits == 1


@sync
async def test_gpu_check_result_is_cached_for_cache_s():
    clock = FakeClock()
    loc, cld = Fake("loc"), Fake("cld")
    calls = 0
    stdout_value = "99, render.exe, 2000\n"

    async def runner():
        nonlocal calls
        calls += 1
        return 0, stdout_value, ""

    async with stack(
        {"loc": loc, "cld": cld},
        _tiers(),
        clock=clock,
        gpu_runner=runner,
        gpu={"on_busy": "reject", "cache_s": 5},
    ) as client:
        assert (await ask(client, "local")).status == 503
        clock.advance(4)
        assert (await ask(client, "local")).status == 503
        assert calls == 1

        clock.advance(2)
        stdout_value = ""
        assert (await ask(client, "local")).status == 200
        assert calls == 2


@sync
async def test_missing_nvidia_smi_disables_check_gracefully():
    loc, cld = Fake("loc"), Fake("cld")
    calls = 0

    async def runner():
        nonlocal calls
        calls += 1
        raise FileNotFoundError("nvidia-smi")

    async with stack(
        {"loc": loc, "cld": cld},
        _tiers(),
        gpu_runner=runner,
        gpu={"on_busy": "reject", "cache_s": 1},
    ) as client:
        assert (await ask(client, "local")).status == 200
        assert (await ask(client, "local")).status == 200
        assert calls == 1
        health = await (await client.get("/health")).json()
        assert health["gpu"]["available"] is False
        assert health["gpu"]["busy"] is False


@sync
async def test_nvidia_smi_timeout_does_not_block_local_request():
    loc, cld = Fake("loc"), Fake("cld")

    async def runner():
        await asyncio.sleep(5)
        return 0, "", ""

    async with stack(
        {"loc": loc, "cld": cld},
        _tiers(),
        gpu_runner=runner,
        gpu={"on_busy": "reject", "timeout_s": 0.05},
    ) as client:
        resp = await ask(client, "local")
        assert resp.status == 200
        assert loc.hits == 1


@sync
async def test_auto_skips_local_estimator_when_gpu_busy():
    est = Fake("est", reply='{"kind": "chat", "confidence": 0.99}')
    loc, cld = Fake("loc"), Fake("cld")
    tiers = {
        "local": {"local": True, "upstreams": [{"name": "loc"}]},
        "cloud": {"upstreams": [{"name": "cld"}]},
        "est": {"local": True, "upstreams": [{"name": "est"}]},
    }

    async def runner():
        return 0, "555, train.py, 5000\n", ""

    async with stack(
        {"loc": loc, "cld": cld, "est": est},
        tiers,
        gpu_runner=runner,
        gpu={"on_busy": "fallback", "fallback_tier": "cloud"},
        routing={
            "default_tier": "local",
            "code_tier": "cloud",
            "estimator": {"tier": "est", "routes": {"chat": "local", "code": "cloud"}},
        },
    ) as client:
        resp = await client.post(
            "/v1/chat/completions",
            json={"model": "auto", "messages": [{"role": "user", "content": "hello"}]},
        )
        assert resp.status == 200
        assert resp.headers["X-Gateway-Tier"] == "cloud"
        assert est.hits == 0
        assert loc.hits == 0
        assert cld.hits == 1

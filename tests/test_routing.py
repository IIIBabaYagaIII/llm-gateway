import json

from helpers import Fake, read_journal, stack, sync


def _base_tiers():
    return {
        "local": {"local": True, "upstreams": [{"name": "loc"}]},
        "cloud": {"upstreams": [{"name": "cld"}]},
        "long": {"upstreams": [{"name": "lng"}]},
    }


def _routing_cfg(**extra):
    return {
        "default_tier": "local",
        "long_tier": "long",
        "long_chars": 120,
        "code_tier": "cloud",
        "reasoning_tier": "cloud",
        "prefixes": {"!local": "local", "!cloud": "cloud", "!long": "long"},
        **extra,
    }


@sync
async def test_auto_prefix_override_strips_prefix_and_does_not_match_partial_word():
    loc, cld, lng = Fake("loc"), Fake("cld"), Fake("lng")
    async with stack({"loc": loc, "cld": cld, "lng": lng}, _base_tiers(), routing=_routing_cfg()) as client:
        resp = await client.post(
            "/v1/chat/completions",
            json={"model": "auto", "messages": [{"role": "user", "content": "!cloud say hi"}]},
        )
        assert resp.status == 200
        assert resp.headers["X-Gateway-Tier"] == "cloud"
        assert resp.headers["X-Gateway-Upstream"] == "cld"
        assert cld.bodies[0]["messages"][0]["content"] == "say hi"

        # "!localhost" must not match "!local"
        resp = await client.post(
            "/v1/chat/completions",
            json={"model": "auto", "messages": [{"role": "user", "content": "!localhost explain why this fails"}]},
        )
        assert resp.status == 200
        assert resp.headers["X-Gateway-Tier"] == "cloud"
        assert cld.bodies[1]["messages"][0]["content"].startswith("!localhost")


@sync
async def test_auto_rules_length_code_reasoning_and_default():
    loc, cld, lng = Fake("loc"), Fake("cld"), Fake("lng")
    async with stack({"loc": loc, "cld": cld, "lng": lng}, _base_tiers(), routing=_routing_cfg()) as client:
        # Plain chat -> default_tier (local)
        r1 = await client.post(
            "/v1/chat/completions",
            json={"model": "auto", "messages": [{"role": "user", "content": "Say hello"}]},
        )
        assert r1.headers["X-Gateway-Tier"] == "local"

        # Code block -> code_tier (cloud)
        r2 = await client.post(
            "/v1/chat/completions",
            json={"model": "auto", "messages": [{"role": "user", "content": "```python\ndef f():\n    return 1\n```"}]},
        )
        assert r2.headers["X-Gateway-Tier"] == "cloud"

        # Reasoning cue -> reasoning_tier (cloud)
        r3 = await client.post(
            "/v1/chat/completions",
            json={"model": "auto", "messages": [{"role": "user", "content": "Prove this step by step"}]},
        )
        assert r3.headers["X-Gateway-Tier"] == "cloud"

        # Long text -> long_tier (long)
        r4 = await client.post(
            "/v1/chat/completions",
            json={"model": "auto", "messages": [{"role": "user", "content": "word " * 40}]},
        )
        assert r4.headers["X-Gateway-Tier"] == "long"


@sync
async def test_auto_estimator_uses_json_schema_and_journals_decision(tmp_path):
    journal_path = tmp_path / "journal.jsonl"
    est = Fake("est", replies=[json.dumps({"kind": "code", "confidence": 0.92})])
    loc, cld, lng = Fake("loc"), Fake("cld"), Fake("lng")
    tiers = {**_base_tiers(), "est": {"local": True, "upstreams": [{"name": "est"}]}}
    routing = _routing_cfg(
        estimator={
            "tier": "est",
            "timeout_s": 2.0,
            "min_confidence": 0.6,
            "routes": {"chat": "local", "code": "cloud", "reasoning": "cloud"},
        }
    )
    async with stack(
        {"loc": loc, "cld": cld, "lng": lng, "est": est},
        tiers,
        routing=routing,
        journal={"path": str(journal_path)},
    ) as client:
        resp = await client.post(
            "/v1/chat/completions",
            json={"model": "auto", "messages": [{"role": "user", "content": "Help with my task"}]},
        )
        assert resp.status == 200
        assert resp.headers["X-Gateway-Tier"] == "cloud"
        assert est.hits == 1
        assert est.bodies[0]["response_format"]["type"] == "json_schema"

        # Prefix override skips estimator completely
        resp2 = await client.post(
            "/v1/chat/completions",
            json={"model": "auto", "messages": [{"role": "user", "content": "!local quick question"}]},
        )
        assert resp2.headers["X-Gateway-Tier"] == "local"
        assert est.hits == 1

    records = read_journal(journal_path)
    assert records[0]["routing"] == {"rule": "estimator:code", "source": "estimator", "confidence": 0.92}
    assert records[1]["routing"] == {"rule": "prefix", "source": "rules"}


@sync
async def test_auto_estimator_failures_fall_back_to_rules(tmp_path):
    journal_path = tmp_path / "journal.jsonl"
    est = Fake("est", mode="500")
    loc, cld, lng = Fake("loc"), Fake("cld"), Fake("lng")
    tiers = {**_base_tiers(), "est": {"local": True, "upstreams": [{"name": "est"}]}}
    routing = _routing_cfg(
        estimator={
            "tier": "est",
            "timeout_s": 0.2,
            "min_confidence": 0.7,
            "routes": {"chat": "local", "code": "cloud"},
        }
    )
    async with stack(
        {"loc": loc, "cld": cld, "lng": lng, "est": est},
        tiers,
        routing=routing,
        journal={"path": str(journal_path)},
    ) as client:
        # Estimator HTTP 500 -> falls back to code rule
        r1 = await client.post(
            "/v1/chat/completions",
            json={"model": "auto", "messages": [{"role": "user", "content": "def add(a, b): return a + b"}]},
        )
        assert r1.status == 200
        assert r1.headers["X-Gateway-Tier"] == "cloud"

    # Low confidence & invalid JSON fall back to rules
    est2 = Fake(
        "est",
        replies=[
            "not-json",
            json.dumps({"kind": "code", "confidence": 0.2}),
        ],
    )
    loc2, cld2, lng2 = Fake("loc"), Fake("cld"), Fake("lng")
    tiers2 = {**_base_tiers(), "est": {"local": True, "upstreams": [{"name": "est"}]}}
    async with stack(
        {"loc": loc2, "cld": cld2, "lng": lng2, "est": est2},
        tiers2,
        routing=routing,
    ) as client:
        r2 = await client.post(
            "/v1/chat/completions",
            json={"model": "auto", "messages": [{"role": "user", "content": "hello"}]},
        )
        assert r2.headers["X-Gateway-Tier"] == "local"

        r3 = await client.post(
            "/v1/chat/completions",
            json={"model": "auto", "messages": [{"role": "user", "content": "hello"}]},
        )
        assert r3.headers["X-Gateway-Tier"] == "local"

    # Timeout falls back to rules
    est3 = Fake("est", mode="hang")
    loc3, cld3, lng3 = Fake("loc"), Fake("cld"), Fake("lng")
    tiers3 = {**_base_tiers(), "est": {"local": True, "upstreams": [{"name": "est"}]}}
    async with stack(
        {"loc": loc3, "cld": cld3, "lng": lng3, "est": est3},
        tiers3,
        routing=routing,
    ) as client:
        r4 = await client.post(
            "/v1/chat/completions",
            json={"model": "auto", "messages": [{"role": "user", "content": "hello"}]},
        )
        assert r4.headers["X-Gateway-Tier"] == "local"


@sync
async def test_models_endpoint_lists_auto_only_when_routing_enabled():
    async with stack({"loc": Fake("loc")}, {"local": {"upstreams": [{"name": "loc"}]}}) as client:
        data = await (await client.get("/v1/models")).json()
        assert [m["id"] for m in data["data"]] == ["local"]

    async with stack(
        {"loc": Fake("loc")},
        {"local": {"upstreams": [{"name": "loc"}]}},
        routing={"default_tier": "local"},
    ) as client:
        data = await (await client.get("/v1/models")).json()
        assert [m["id"] for m in data["data"]] == ["local", "auto"]

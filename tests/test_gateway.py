from helpers import STREAM_CHUNKS, Fake, FakeClock, ask, read_journal, stack, sync


def one(name="a", **extra):
    return {"upstreams": [{"name": name, **extra}]}


@sync
async def test_plain_answer_is_proxied_with_tier_model_replaced():
    a = Fake("a")
    async with stack({"a": a}, {"t": one()}) as client:
        resp = await ask(client, "t", temperature=0.2)
        assert resp.status == 200
        data = await resp.json()
        assert data["choices"][0]["message"]["content"] == "hello from a"
        assert resp.headers["X-Gateway-Upstream"] == "a"
        assert resp.headers["X-Gateway-Attempts"] == "1"
    # the client asked for tier "t"; the upstream gets its own model name
    assert a.bodies[0]["model"] == "a-model"
    assert a.bodies[0]["temperature"] == 0.2


@sync
async def test_missing_tier_uses_default_tier():
    a, b = Fake("a"), Fake("b")
    async with stack({"a": a, "b": b}, {"x": one("a"), "y": one("b")}, default_tier="y") as client:
        resp = await ask(client)
        assert resp.headers["X-Gateway-Upstream"] == "b"


@sync
async def test_streaming_is_relayed_unchanged():
    a = Fake("a", "stream")
    async with stack({"a": a}, {"t": one()}) as client:
        resp = await ask(client, "t", stream=True)
        assert resp.status == 200
        assert resp.headers["Content-Type"].startswith("text/event-stream")
        assert (await resp.read()).decode() == "".join(STREAM_CHUNKS)
    assert a.bodies[0]["stream"] is True


@sync
async def test_interrupted_stream_ends_with_error_event_and_cools_upstream():
    a = Fake("a", "stream_cut")
    async with stack({"a": a}, {"t": one()}) as client:
        resp = await ask(client, "t", stream=True)
        text = (await resp.read()).decode()
        assert '"code": "stream_error"' in text
        assert text.endswith("data: [DONE]\n\n")
        health = await (await client.get("/health")).json()
        assert health["tiers"]["t"]["upstreams"][0]["cooldown_remaining_s"] > 0


@sync
async def test_cascade_to_next_upstream_on_500():
    a, b = Fake("a", "500"), Fake("b")
    async with stack({"a": a, "b": b}, {"t": {"upstreams": [{"name": "a"}, {"name": "b"}]}}) as client:
        resp = await ask(client, "t")
        assert resp.status == 200
        assert resp.headers["X-Gateway-Upstream"] == "b"
        assert resp.headers["X-Gateway-Attempts"] == "2"
    assert (a.hits, b.hits) == (1, 1)


@sync
async def test_cascade_on_timeout():
    a, b = Fake("a", "hang"), Fake("b")
    tiers = {"t": {"upstreams": [{"name": "a", "timeout_s": 0.2}, {"name": "b"}]}}
    async with stack({"a": a, "b": b}, tiers) as client:
        resp = await ask(client, "t")
        assert resp.status == 200
        assert resp.headers["X-Gateway-Upstream"] == "b"


@sync
async def test_cascade_on_non_json_answer():
    a, b = Fake("a", "garbage"), Fake("b")
    async with stack({"a": a, "b": b}, {"t": {"upstreams": [{"name": "a"}, {"name": "b"}]}}) as client:
        resp = await ask(client, "t")
        assert resp.headers["X-Gateway-Upstream"] == "b"


@sync
async def test_stream_falls_back_before_the_first_byte():
    a, b = Fake("a", "500"), Fake("b", "stream")
    async with stack({"a": a, "b": b}, {"t": {"upstreams": [{"name": "a"}, {"name": "b"}]}}) as client:
        resp = await ask(client, "t", stream=True)
        assert (await resp.read()).decode() == "".join(STREAM_CHUNKS)
        assert resp.headers["X-Gateway-Upstream"] == "b"


@sync
async def test_fallback_tier_is_used_after_the_tier_fails():
    a, b = Fake("a", "500"), Fake("b")
    tiers = {"local": {"upstreams": [{"name": "a"}], "fallback": "cloud"}, "cloud": one("b")}
    async with stack({"a": a, "b": b}, tiers) as client:
        resp = await ask(client, "local")
        assert resp.status == 200
        assert resp.headers["X-Gateway-Upstream"] == "b"
        # the other direction has no fallback
        b.mode = "500"
        resp = await ask(client, "cloud")
        assert resp.status == 502


@sync
async def test_all_upstreams_failing_gives_openai_shaped_502():
    a = Fake("a", "500")
    async with stack({"a": a}, {"t": one()}) as client:
        resp = await ask(client, "t")
        assert resp.status == 502
        err = (await resp.json())["error"]
        assert err["code"] == "all_upstreams_failed"
        assert err["type"] == "upstream_error"
        assert "boom" in err["message"]


@sync
async def test_client_error_is_passed_through_without_cascade():
    a, b = Fake("a", "400"), Fake("b")
    async with stack({"a": a, "b": b}, {"t": {"upstreams": [{"name": "a"}, {"name": "b"}]}}) as client:
        resp = await ask(client, "t")
        assert resp.status == 400
        assert (await resp.json())["error"]["message"] == "bad request"
        assert b.hits == 0
        # a client mistake must not put the upstream on cooldown
        await ask(client, "t")
        assert a.hits == 2


@sync
async def test_failed_upstream_is_skipped_until_cooldown_ends():
    clock = FakeClock()
    a, b = Fake("a", "500"), Fake("b")
    tiers = {"t": {"upstreams": [{"name": "a"}, {"name": "b"}]}}
    async with stack({"a": a, "b": b}, tiers, clock, cooldown={"base_s": 5, "max_s": 60}) as client:
        await ask(client, "t")
        await ask(client, "t")
        assert a.hits == 1  # second request did not touch the cooling upstream
        clock.advance(6)
        a.mode = "ok"
        resp = await ask(client, "t")
        assert resp.headers["X-Gateway-Upstream"] == "a"
        assert a.hits == 2
        # success resets the failure counter
        health = await (await client.get("/health")).json()
        assert health["tiers"]["t"]["upstreams"][0]["cooldown_remaining_s"] == 0


@sync
async def test_cooldown_doubles_on_repeated_failures_and_respects_max():
    clock = FakeClock()
    a = Fake("a", "500")
    async with stack({"a": a}, {"t": one()}, clock, cooldown={"base_s": 5, "max_s": 12}) as client:
        remaining = []
        for _ in range(3):
            await ask(client, "t")
            health = await (await client.get("/health")).json()
            remaining.append(health["tiers"]["t"]["upstreams"][0]["cooldown_remaining_s"])
            clock.advance(100)
        assert remaining == [5, 10, 12]


@sync
async def test_retry_after_from_upstream_extends_the_cooldown():
    a = Fake("a", "429")
    async with stack({"a": a}, {"t": one()}, cooldown={"base_s": 1, "max_s": 60}) as client:
        await ask(client, "t")
        health = await (await client.get("/health")).json()
        assert health["tiers"]["t"]["upstreams"][0]["cooldown_remaining_s"] == 7


@sync
async def test_only_cooling_upstreams_give_503_with_retry_after():
    a = Fake("a", "500")
    async with stack({"a": a}, {"t": one()}, cooldown={"base_s": 5, "max_s": 60}) as client:
        await ask(client, "t")
        resp = await ask(client, "t")
        assert resp.status == 503
        assert resp.headers["Retry-After"] == "5"
        assert (await resp.json())["error"]["code"] == "tier_unavailable"
        assert a.hits == 1


@sync
async def test_rpm_limit_answers_429_and_recovers():
    clock = FakeClock()
    a = Fake("a")
    async with stack({"a": a}, {"t": one(rpm=2)}, clock) as client:
        assert (await ask(client, "t")).status == 200
        clock.advance(10)
        assert (await ask(client, "t")).status == 200
        resp = await ask(client, "t")
        assert resp.status == 429
        assert resp.headers["Retry-After"] == "50"  # first request leaves the window in 50 s
        assert (await resp.json())["error"]["code"] == "rate_limit_exceeded"
        assert a.hits == 2
        clock.advance(51)
        assert (await ask(client, "t")).status == 200


@sync
async def test_rpd_limit_holds_for_a_day():
    clock = FakeClock()
    a = Fake("a")
    async with stack({"a": a}, {"t": one(rpd=1)}, clock) as client:
        assert (await ask(client, "t")).status == 200
        clock.advance(3600)
        assert (await ask(client, "t")).status == 429
        clock.advance(86400)
        assert (await ask(client, "t")).status == 200


@sync
async def test_limited_upstream_is_skipped_for_the_next_one():
    a, b = Fake("a"), Fake("b")
    tiers = {"t": {"upstreams": [{"name": "a", "rpm": 1}, {"name": "b"}]}}
    async with stack({"a": a, "b": b}, tiers) as client:
        assert (await ask(client, "t")).headers["X-Gateway-Upstream"] == "a"
        assert (await ask(client, "t")).headers["X-Gateway-Upstream"] == "b"


@sync
async def test_api_key_comes_from_environment(monkeypatch):
    monkeypatch.setenv("GW_TEST_KEY", "k-123")
    a, b = Fake("a"), Fake("b")
    tiers = {"t": {"upstreams": [{"name": "a", "api_key_env": "GW_TEST_KEY"}, {"name": "b"}]}}
    async with stack({"a": a, "b": b}, tiers) as client:
        await ask(client, "t")
        a.mode = "500"
        await ask(client, "t")
    assert a.auth == ["Bearer k-123", "Bearer k-123"]
    assert b.auth == [None]


@sync
async def test_request_validation():
    async with stack({"a": Fake("a")}, {"t": one()}) as client:
        resp = await client.post("/v1/chat/completions", data=b"{oops")
        assert resp.status == 400
        assert (await resp.json())["error"]["code"] == "invalid_json"
        resp = await client.post("/v1/chat/completions", json={"model": "t"})
        assert resp.status == 400
        resp = await client.post("/v1/chat/completions", json=[1])
        assert resp.status == 400
        resp = await ask(client, "nope")
        assert resp.status == 404
        assert (await resp.json())["error"]["code"] == "model_not_found"


@sync
async def test_models_and_health_endpoints():
    tiers = {"local": {"upstreams": [{"name": "a", "rpm": 5}], "fallback": "cloud"}, "cloud": one("b")}
    async with stack({"a": Fake("a"), "b": Fake("b")}, tiers) as client:
        models = await (await client.get("/v1/models")).json()
        assert [m["id"] for m in models["data"]] == ["local", "cloud"]
        await ask(client, "local")
        health = await (await client.get("/health")).json()
        assert health["status"] == "ok"
        first = health["tiers"]["local"]["upstreams"][0]
        assert (first["name"], first["requests_last_minute"], first["rpm"]) == ("a", 1, 5)
        assert health["tiers"]["local"]["fallback"] == "cloud"


@sync
async def test_journal_has_metadata_but_no_prompt_text(tmp_path):
    path = tmp_path / "journal.jsonl"
    a, b = Fake("a", "500"), Fake("b")
    tiers = {"t": {"upstreams": [{"name": "a"}, {"name": "b"}]}}
    async with stack({"a": a, "b": b}, tiers, journal={"path": str(path)}) as client:
        await ask(client, "t")
    raw = path.read_text(encoding="utf-8")
    assert "secret question" not in raw
    assert "hello from" not in raw
    (record,) = read_journal(path)
    assert record["tier"] == "t" and record["status"] == 200 and record["upstream"] == "b"
    assert [x["outcome"] for x in record["attempts"]] == ["http_error", "ok"]
    assert record["attempts"][0]["status"] == 500
    assert record["usage"]["total_tokens"] == 8
    assert record["messages_count"] == 1


@sync
async def test_journal_can_include_prompts_when_asked(tmp_path):
    path = tmp_path / "nested" / "journal.jsonl"
    async with stack({"a": Fake("a")}, {"t": one()}, journal={"path": str(path), "include_prompts": True}) as client:
        await ask(client, "t")
    (record,) = read_journal(path)
    assert record["messages"][0]["content"] == "secret question"


@sync
async def test_failed_requests_are_journaled_too(tmp_path):
    path = tmp_path / "journal.jsonl"
    async with stack({"a": Fake("a", "500")}, {"t": one()}, journal={"path": str(path)}) as client:
        await ask(client, "t")
    (record,) = read_journal(path)
    assert record["status"] == 502 and record["upstream"] is None

"""aiohttp application: routes, cascade over upstreams, command line."""

from __future__ import annotations

import argparse
import asyncio
import logging
import math
import sys
import time
import uuid
from collections.abc import Callable
from dataclasses import dataclass
from typing import Any

import aiohttp
from aiohttp import web

from . import __version__
from .config import Config, ConfigError, Upstream, load_config
from .gpu import GpuChecker, Runner
from .journal import Journal
from .limits import Cooldown, RateLimiter
from .routing import RoutingDecision, resolve_auto
from .secrets_filter import matched_kinds, scan_payload
from .upstream import Failure, call_upstream

log = logging.getLogger("llm_gateway")


@dataclass
class UpstreamState:
    limiter: RateLimiter
    cooldown: Cooldown


@dataclass
class Gateway:
    config: Config
    journal: Journal
    states: dict[str, UpstreamState]
    clock: Callable[[], float]
    gpu: GpuChecker | None = None


GATEWAY = web.AppKey("gateway", Gateway)
SESSION = web.AppKey("session", aiohttp.ClientSession)


def error_response(
    status: int,
    message: str,
    err_type: str,
    code: str,
    headers: dict[str, str] | None = None,
) -> web.Response:
    """Every error the gateway produces has the OpenAI error shape."""
    body = {"error": {"message": message, "type": err_type, "code": code}}
    return web.json_response(body, status=status, headers=headers)


def _retry_header(seconds: float) -> dict[str, str]:
    return {"Retry-After": str(max(1, math.ceil(seconds)))}


def _usage(body: dict[str, Any] | None) -> dict[str, int] | None:
    usage = (body or {}).get("usage")
    if not isinstance(usage, dict):
        return None
    return {k: v for k, v in usage.items() if isinstance(v, int) and not isinstance(v, bool)}


async def chat_completions(request: web.Request) -> web.StreamResponse:
    gw = request.app[GATEWAY]
    cfg = gw.config
    started = time.perf_counter()
    request_id = uuid.uuid4().hex[:12]

    try:
        body = await request.json()
    except ValueError:
        return error_response(400, "request body must be valid JSON", "invalid_request_error", "invalid_json")
    if not isinstance(body, dict) or not isinstance(body.get("messages"), list) or not body["messages"]:
        return error_response(
            400, "'messages' must be a non-empty list", "invalid_request_error", "invalid_messages"
        )

    requested_model = body.get("model") or cfg.default_tier
    outgoing_messages = body["messages"]
    routing_decision: RoutingDecision | None = None

    secret_kinds: list[str] = []
    if cfg.secrets_filter and cfg.secrets_filter.enabled:
        secret_kinds = matched_kinds(scan_payload(body))
    allow_cloud = not secret_kinds

    if requested_model == "auto" and cfg.routing and cfg.routing.enabled:
        est_cfg = cfg.routing.estimator
        allow_estimator = allow_cloud or bool(est_cfg is not None and cfg.tiers[est_cfg.tier].local)
        routing_decision, outgoing_messages = await resolve_auto(
            request.app[SESSION],
            cfg,
            outgoing_messages,
            gw.states,
            gw.clock,
            gpu_checker=gw.gpu,
            allow_estimator=allow_estimator,
        )
        tier = routing_decision.tier
    else:
        tier = requested_model
        if tier not in cfg.tiers:
            return error_response(
                404, f"unknown tier {tier!r}; see GET /v1/models", "invalid_request_error", "model_not_found"
            )
    stream = body.get("stream") is True

    attempts: list[dict[str, Any]] = []
    limited: list[float] = []
    cooling: list[float] = []
    last_failure: Failure | None = None
    gpu_busy = False
    gpu_action: str | None = None
    secret_action: str | None = None

    def finish(
        status: int,
        upstream: str | None,
        usage: dict[str, int] | None = None,
        extra: dict[str, Any] | None = None,
    ) -> None:
        record: dict[str, Any] = {
            "id": request_id,
            "tier": tier,
            "stream": stream,
            "status": status,
            "upstream": upstream,
            "attempts": attempts,
            "latency_ms": round((time.perf_counter() - started) * 1000),
            "messages_count": len(outgoing_messages),
        }
        if routing_decision is not None:
            routing_info: dict[str, Any] = {
                "rule": routing_decision.rule,
                "source": routing_decision.source,
            }
            if routing_decision.confidence is not None:
                routing_info["confidence"] = routing_decision.confidence
            if routing_decision.fallback_reason is not None:
                routing_info["fallback_reason"] = routing_decision.fallback_reason
            record["routing"] = routing_info
        if gpu_busy:
            record["gpu_busy"] = True
            if gpu_action is not None:
                record["gpu_action"] = gpu_action
        if secret_kinds:
            record["secret_kinds"] = secret_kinds
            if secret_action is not None:
                record["secret_action"] = secret_action
        if extra:
            record.update(extra)
        if usage:
            record["usage"] = usage
        # Never write prompt contents to the journal when a potential secret was detected.
        gw.journal.write(record, None if secret_kinds else outgoing_messages)

    if secret_kinds and not cfg.tiers[tier].local:
        assert cfg.secrets_filter is not None
        if cfg.secrets_filter.on_match == "local" and cfg.secrets_filter.local_tier is not None:
            secret_action = "redirected_local"
            tier = cfg.secrets_filter.local_tier
        else:
            secret_action = "rejected"
            finish(400, None)
            return error_response(
                400,
                f"request contains potential secret ({', '.join(secret_kinds)}) and cannot be sent to cloud tier {tier!r}",
                "invalid_request_error",
                "secret_detected",
            )

    if gw.gpu is not None and cfg.tiers[tier].local:
        gpu_status = await gw.gpu.check()
        if gpu_status.busy:
            gpu_busy = True
            assert cfg.gpu is not None
            fb = cfg.gpu.fallback_tier or cfg.tiers[tier].fallback if cfg.gpu.on_busy == "fallback" else None
            if fb is not None and (allow_cloud or cfg.tiers[fb].local):
                gpu_action = "fallback"
                tier = fb
            else:
                gpu_action = "rejected"
                finish(503, None, extra={"foreign_processes": list(gpu_status.foreign_processes)})
                return error_response(
                    503,
                    f"local GPU is busy ({', '.join(gpu_status.foreign_processes)})",
                    "upstream_error",
                    "gpu_busy",
                    _retry_header(cfg.gpu.cache_s),
                )

    chain = cfg.chain(tier)
    if not allow_cloud:
        chain = [up for up in chain if cfg.tiers[up.tier].local]

    for up in chain:
        state = gw.states[up.name]
        now = gw.clock()
        wait = state.cooldown.remaining(now)
        if wait > 0:
            cooling.append(wait)
            attempts.append({"upstream": up.name, "outcome": "cooldown"})
            continue
        wait = state.limiter.retry_after(now)
        if wait > 0:
            limited.append(wait)
            attempts.append({"upstream": up.name, "outcome": "rate_limited"})
            continue

        state.limiter.record(now)
        payload = {**body, "model": up.model, "messages": outgoing_messages}
        result = await call_upstream(request.app[SESSION], up, payload, stream)

        if isinstance(result, Failure):
            attempts.append(
                {"upstream": up.name, "outcome": result.kind, "status": result.status}
            )
            last_failure = result
            if not result.retryable:
                # The request itself is wrong: another upstream would reject it too.
                finish(result.status or 400, up.name)
                return error_response(
                    result.status or 400, result.message, "invalid_request_error", "upstream_rejected"
                )
            pause = state.cooldown.fail(gw.clock(), result.retry_after)
            log.warning("upstream %s failed (%s); cooling down %.0f s", up.name, result.kind, pause)
            continue

        state.cooldown.success()
        headers = {
            "X-Request-Id": request_id,
            "X-Gateway-Tier": up.tier,
            "X-Gateway-Upstream": up.name,
            "X-Gateway-Attempts": str(len(attempts) + 1),
        }
        if not stream:
            attempts.append({"upstream": up.name, "outcome": "ok", "status": 200})
            finish(200, up.name, _usage(result.body))
            return web.json_response(result.body, headers=headers)
        return await _relay_stream(request, gw, up, result.response, headers, attempts, finish)

    # Nothing answered.
    if any(a["outcome"] not in ("cooldown", "rate_limited") for a in attempts):
        detail = f" (last: {last_failure.message})" if last_failure else ""
        finish(502, None)
        return error_response(
            502, f"all upstreams of tier {tier!r} failed{detail}", "upstream_error", "all_upstreams_failed"
        )
    if limited:
        finish(429, None)
        return error_response(
            429, f"rate limit reached for tier {tier!r}", "rate_limit_error", "rate_limit_exceeded",
            _retry_header(min(limited)),
        )
    finish(503, None)
    return error_response(
        503, f"all upstreams of tier {tier!r} are cooling down", "upstream_error", "tier_unavailable",
        _retry_header(min(cooling)),
    )


async def _relay_stream(
    request: web.Request,
    gw: Gateway,
    up: Upstream,
    upstream_resp: aiohttp.ClientResponse,
    headers: dict[str, str],
    attempts: list[dict[str, Any]],
    finish: Callable[..., None],
) -> web.StreamResponse:
    """Copy the upstream SSE stream to the client byte for byte."""
    out = web.StreamResponse(
        status=200,
        headers={"Content-Type": "text/event-stream", "Cache-Control": "no-cache", **headers},
    )
    await out.prepare(request)
    outcome = "ok"
    try:
        async for chunk in upstream_resp.content.iter_any():
            await out.write(chunk)
    except (asyncio.TimeoutError, aiohttp.ClientError):
        # Headers are already sent, so the fallback is impossible: tell the client in-band.
        outcome = "stream_error"
        gw.states[up.name].cooldown.fail(gw.clock())
        message = '{"error": {"message": "upstream stream interrupted", "type": "upstream_error", "code": "stream_error"}}'
        await out.write(f"data: {message}\n\ndata: [DONE]\n\n".encode())
    except ConnectionResetError:
        outcome = "client_disconnected"
    finally:
        upstream_resp.close()
    attempts.append({"upstream": up.name, "outcome": outcome, "status": 200})
    finish(200, up.name)
    try:
        await out.write_eof()
    except ConnectionResetError:
        pass
    return out


async def models(request: web.Request) -> web.Response:
    cfg = request.app[GATEWAY].config
    data = [{"id": name, "object": "model", "owned_by": "llm-gateway"} for name in cfg.tiers]
    if cfg.routing and cfg.routing.enabled:
        data.append({"id": "auto", "object": "model", "owned_by": "llm-gateway"})
    return web.json_response({"object": "list", "data": data})


async def health(request: web.Request) -> web.Response:
    gw = request.app[GATEWAY]
    now = gw.clock()
    tiers = {}
    for name, tier in gw.config.tiers.items():
        tiers[name] = {
            "fallback": tier.fallback,
            "upstreams": [
                {
                    "name": up.name,
                    "cooldown_remaining_s": round(gw.states[up.name].cooldown.remaining(now), 1),
                    "requests_last_minute": gw.states[up.name].limiter.used_last_minute(now),
                    "rpm": up.rpm,
                    "rpd": up.rpd,
                }
                for up in tier.upstreams
            ],
        }
    payload_out: dict[str, Any] = {"status": "ok", "version": __version__, "tiers": tiers}
    if gw.gpu is not None and gw.gpu.last_status is not None:
        payload_out["gpu"] = {
            "available": gw.gpu.last_status.available,
            "busy": gw.gpu.last_status.busy,
            "foreign_processes": list(gw.gpu.last_status.foreign_processes),
        }
    return web.json_response(payload_out)


def build_app(
    config: Config,
    clock: Callable[[], float] = time.monotonic,
    gpu_runner: Runner | None = None,
) -> web.Application:
    states = {
        up.name: UpstreamState(RateLimiter(up.rpm, up.rpd), Cooldown(config.cooldown_base_s, config.cooldown_max_s))
        for tier in config.tiers.values()
        for up in tier.upstreams
    }
    gpu = GpuChecker(config.gpu, clock=clock, runner=gpu_runner) if config.gpu and config.gpu.enabled else None
    app = web.Application()
    app[GATEWAY] = Gateway(config, Journal(config.journal_path, config.journal_include_prompts), states, clock, gpu)

    async def session_ctx(app: web.Application):
        async with aiohttp.ClientSession() as session:
            app[SESSION] = session
            yield

    app.cleanup_ctx.append(session_ctx)
    app.router.add_post("/v1/chat/completions", chat_completions)
    app.router.add_get("/v1/models", models)
    app.router.add_get("/health", health)
    return app


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        prog="llm-gateway",
        description="OpenAI-compatible gateway with model tiers, fallback cascade and rate limits.",
    )
    parser.add_argument("--config", default="config.yaml", help="path to the YAML config (default: config.yaml)")
    parser.add_argument("--host", help="override the host from the config")
    parser.add_argument("--port", type=int, help="override the port from the config")
    parser.add_argument("--check", action="store_true", help="validate the config, print the tiers and exit")
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    logging.basicConfig(stream=sys.stderr, level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    try:
        config = load_config(args.config)
    except ConfigError as exc:
        print(f"config error: {exc}", file=sys.stderr)
        return 2
    if args.check:
        for name in config.tiers:
            print(f"{name}: " + " -> ".join(up.name for up in config.chain(name)))
        return 0
    web.run_app(
        build_app(config),
        host=args.host or config.host,
        port=args.port if args.port is not None else config.port,
        print=None,
    )
    return 0


if __name__ == "__main__":
    sys.exit(main())

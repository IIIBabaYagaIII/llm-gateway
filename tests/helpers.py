"""Fake upstream servers and a test stack around the gateway app."""

from __future__ import annotations

import asyncio
import functools
import json
from contextlib import AsyncExitStack, asynccontextmanager
from typing import Any

from aiohttp import web
from aiohttp.test_utils import TestClient, TestServer

from llm_gateway.config import parse_config
from llm_gateway.server import build_app

STREAM_CHUNKS = [
    'data: {"choices":[{"delta":{"content":"Hel"}}]}\n\n',
    'data: {"choices":[{"delta":{"content":"lo"}}]}\n\n',
    "data: [DONE]\n\n",
]


class Fake:
    """An upstream whose behaviour is chosen by `mode` and can change between requests."""

    def __init__(self, name: str, mode: str = "ok", *, reply: str | None = None, replies: list[str] | None = None) -> None:
        self.name = name
        self.mode = mode
        self.reply = reply
        self.replies = list(replies) if replies is not None else None
        self.hits = 0
        self.bodies: list[dict[str, Any]] = []
        self.auth: list[str | None] = []

    async def chat(self, request: web.Request) -> web.StreamResponse:
        self.hits += 1
        body = await request.json()
        self.bodies.append(body)
        self.auth.append(request.headers.get("Authorization"))
        mode = self.mode
        if mode == "ok":
            if self.replies:
                content = self.replies.pop(0)
            elif self.reply is not None:
                content = self.reply
            else:
                content = f"hello from {self.name}"
            return web.json_response(
                {
                    "id": "chatcmpl-1",
                    "object": "chat.completion",
                    "model": body["model"],
                    "choices": [
                        {"index": 0, "message": {"role": "assistant", "content": content}}
                    ],
                    "usage": {"prompt_tokens": 5, "completion_tokens": 3, "total_tokens": 8},
                }
            )
        if mode == "500":
            return web.json_response({"error": {"message": "boom"}}, status=500)
        if mode == "400":
            return web.json_response({"error": {"message": "bad request"}}, status=400)
        if mode == "429":
            return web.json_response({"error": {"message": "slow down"}}, status=429, headers={"Retry-After": "7"})
        if mode == "garbage":
            return web.Response(text="<html>not json</html>")
        if mode == "hang":
            await asyncio.sleep(30)
        if mode in ("stream", "stream_cut"):
            resp = web.StreamResponse(headers={"Content-Type": "text/event-stream"})
            await resp.prepare(request)
            chunks = STREAM_CHUNKS if mode == "stream" else STREAM_CHUNKS[:1]
            for chunk in chunks:
                await resp.write(chunk.encode())
            if mode == "stream_cut":
                await asyncio.sleep(0.05)
                request.transport.abort()
                return resp
            await resp.write_eof()
            return resp
        raise AssertionError(f"unknown mode {mode}")


class FakeClock:
    def __init__(self) -> None:
        self.now = 1000.0

    def __call__(self) -> float:
        return self.now

    def advance(self, seconds: float) -> None:
        self.now += seconds


def sync(fn):
    """Run an async test body in its own event loop (no pytest plugin needed)."""

    @functools.wraps(fn)
    def wrapper(*args, **kwargs):
        return asyncio.run(fn(*args, **kwargs))

    return wrapper


@asynccontextmanager
async def stack(fakes: dict[str, Fake], tiers: dict[str, Any], clock=None, gpu_runner=None, **top):
    """Start fake upstreams and a gateway client.

    `tiers` is a config `tiers` section where upstreams may omit `base_url` and `model`:
    they are filled in from the fake server with the same name.
    """
    async with AsyncExitStack() as exit_stack:
        urls = {}
        for name, fake in fakes.items():
            app = web.Application()
            app.router.add_post("/v1/chat/completions", fake.chat)
            server = await exit_stack.enter_async_context(TestServer(app))
            urls[name] = str(server.make_url("/v1"))
        for tier in tiers.values():
            for up in tier["upstreams"]:
                up.setdefault("base_url", urls[up["name"]])
                up.setdefault("model", f"{up['name']}-model")
        config = parse_config({"tiers": tiers, **top})
        client = await exit_stack.enter_async_context(
            TestClient(TestServer(build_app(config, clock or FakeClock(), gpu_runner=gpu_runner)))
        )
        yield client


def ask(client: TestClient, tier: str | None = None, **extra):
    body = {"messages": [{"role": "user", "content": "secret question"}], **extra}
    if tier:
        body["model"] = tier
    return client.post("/v1/chat/completions", json=body)


def read_journal(path) -> list[dict[str, Any]]:
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines()]

"""One call to an upstream OpenAI-compatible server."""

from __future__ import annotations

import asyncio
import json
from dataclasses import dataclass
from typing import Any

import aiohttp

from .config import Upstream

# Statuses that mean "this upstream is unhealthy or busy": try the next one.
RETRYABLE_STATUSES = {401, 403, 408, 429}


@dataclass
class Failure:
    kind: str                      # timeout, connection_error, bad_response, http_error
    message: str
    status: int | None = None
    retry_after: float | None = None
    retryable: bool = True


@dataclass
class Opened:
    """A successful upstream answer: a parsed body, or a live stream to relay."""

    response: aiohttp.ClientResponse
    body: dict[str, Any] | None = None


def error_message(raw: bytes) -> str:
    """Pull a readable message out of an upstream error body."""
    try:
        data = json.loads(raw)
        err = data.get("error")
        if isinstance(err, dict) and isinstance(err.get("message"), str):
            return err["message"]
        if isinstance(err, str):
            return err
    except (ValueError, AttributeError):
        pass
    return raw.decode("utf-8", errors="replace")[:300] or "empty error body"


def _retry_after(resp: aiohttp.ClientResponse) -> float | None:
    value = resp.headers.get("Retry-After")
    try:
        return max(float(value), 0.0) if value is not None else None
    except ValueError:
        return None


async def call_upstream(
    session: aiohttp.ClientSession,
    up: Upstream,
    payload: dict[str, Any],
    stream: bool,
) -> Opened | Failure:
    headers = {"Content-Type": "application/json"}
    key = up.api_key()
    if key:
        headers["Authorization"] = f"Bearer {key}"
    if stream:
        timeout = aiohttp.ClientTimeout(total=None, sock_connect=up.timeout_s, sock_read=up.timeout_s)
    else:
        timeout = aiohttp.ClientTimeout(total=up.timeout_s)

    resp = None
    try:
        resp = await session.post(up.chat_url, json=payload, headers=headers, timeout=timeout)
        if resp.status >= 400:
            raw = await resp.read()
            resp.release()
            retryable = resp.status >= 500 or resp.status in RETRYABLE_STATUSES
            return Failure(
                "http_error",
                error_message(raw),
                status=resp.status,
                retry_after=_retry_after(resp),
                retryable=retryable,
            )
        if stream:
            return Opened(resp)
        raw = await resp.read()
        resp.release()
        try:
            body = json.loads(raw)
        except ValueError:
            return Failure("bad_response", "upstream returned a body that is not JSON", status=resp.status)
        if not isinstance(body, dict):
            return Failure("bad_response", "upstream returned an unexpected JSON value", status=resp.status)
        return Opened(resp, body)
    except asyncio.TimeoutError:
        if resp is not None:
            resp.close()
        return Failure("timeout", f"no answer within {up.timeout_s:g} s")
    except aiohttp.ClientError as exc:
        if resp is not None:
            resp.close()
        return Failure("connection_error", type(exc).__name__)

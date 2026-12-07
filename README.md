# llm-gateway

A small OpenAI-compatible gateway that sits between your tools and one or more model servers.
Clients talk to a single `/v1/chat/completions` endpoint and pick a **tier** (for example `local` or `cloud`).
The gateway forwards the request to the first healthy upstream of that tier, falls back to the next upstream or to a fallback tier when one fails, pauses upstreams that keep failing, and enforces per-upstream request limits.

## What it does

- Speaks the OpenAI chat completions protocol, including `stream: true` (server-sent events are relayed unchanged).
- Tiers: a tier is an ordered list of upstreams, optionally with a fallback tier. The client selects a tier through the `model` field; the gateway replaces it with the upstream's real model name.
- `model: auto` routing: classifies requests with deterministic rules (explicit prefixes, length, code and reasoning signals) and an optional local JSON-schema estimator, falling back to rules on failure or low confidence.
- GPU occupancy check: inspects `nvidia-smi` (with caching and timeout) before sending work to `local: true` tiers, either returning `503 gpu_busy` or shifting to a fallback tier.
- Secrets filter: scans payloads for API keys, tokens, and private keys so requests with detected secrets never reach cloud tiers (`400 secret_detected` or redirect to a local tier, with only secret kinds journaled).
- Cascade: on a timeout, a connection error, a non-JSON answer, or HTTP 401/403/408/429/5xx the next upstream is tried. Other 4xx errors mean the request itself is wrong and are returned to the client as they are.
- Cooldown: a failed upstream is skipped for `base_s` seconds, doubling on each consecutive failure up to `max_s`; a `Retry-After` from the upstream is honoured. A success resets it.
- Limits: `rpm` and `rpd` per upstream (sliding windows). An exhausted upstream is skipped; if nothing else can answer, the client gets `429` with `Retry-After`.
- Errors always come back in the OpenAI error shape (`{"error": {"message", "type", "code"}}`).
- Journal: one JSON line per request with tier, upstream attempts, status, latency and token usage. Prompt text is **not** written unless `journal.include_prompts` is set (and never when the secrets filter matches).

## Architecture

```mermaid
flowchart LR
    C[Client / OpenAI SDK] -->|POST /v1/chat/completions| SF{Secrets filter}
    SF -->|secret & reject| E400[400 secret_detected]
    SF -->|clean or local| R{model = auto?}
    R -->|yes| RT[Rules + optional JSON estimator]
    R -->|no| G[GPU check for local tier]
    RT --> G
    G -->|busy & reject| E503[503 gpu_busy]
    G -->|free| T1[Tier: local]
    G -->|busy & fallback| T2[Tier: cloud]
    T1 --> U1[llama.cpp / Ollama]
    T1 -. fallback if clean .-> T2
    T2 --> U2[OpenAI-compatible provider]
    G --> J[(journal.jsonl)]
```

For every request the gateway resolves the target tier (handling `model: auto` if configured), checks the secrets filter and local GPU occupancy, walks the chain `tier upstreams -> fallback tier upstreams` (blocking cloud fallbacks when a secret was detected) and, for each upstream: skips it during a cooldown, skips it when its limit is used up, otherwise calls it and either answers the client or moves on.

Source layout (`src/llm_gateway/`): `config.py` (loading and validation), `routing.py` (`model: auto` rules and estimator), `gpu.py` (`nvidia-smi` check), `secrets_filter.py` (payload secret scanning), `limits.py` (sliding-window limits and cooldown), `upstream.py` (one upstream call), `server.py` (routes, cascade, CLI), `journal.py`.

## Install

```bash
uv sync
uv run llm-gateway --help
```

Requires Python 3.11+. Dependencies: `aiohttp`, `pyyaml`.

## Configure

Copy `config.example.yaml` to `config.yaml` and edit it. Keys for cloud providers are read from the environment variable named in `api_key_env`; they are never stored in the file.

```bash
uv run llm-gateway --config config.yaml --check
```

With the example config this prints the order in which upstreams are tried:

```
local: llama-cpp -> cloud-primary
cloud: cloud-primary
```

Unknown keys, bad URLs, non-positive limits, unknown fallback tiers and fallback cycles are rejected at start with a message and exit code 2.

## Run

```bash
uv run llm-gateway --config config.yaml
```

Endpoints: `POST /v1/chat/completions`, `GET /v1/models` (lists the tiers), `GET /health` (cooldowns and request counters per upstream).

### curl

```bash
curl -i http://127.0.0.1:8000/v1/chat/completions \
  -H "Content-Type: application/json" \
  -d '{"model": "local", "messages": [{"role": "user", "content": "Say hello"}]}'
```

The gateway adds `X-Request-Id`, `X-Gateway-Tier` (which tier answered), `X-Gateway-Upstream` (which upstream answered) and `X-Gateway-Attempts` headers. With a fake upstream named `llama-cpp` (this is exactly what `tests/test_readme.py` runs) the body is:

```json
{
  "id": "chatcmpl-1",
  "object": "chat.completion",
  "model": "local-model",
  "choices": [
    {
      "index": 0,
      "message": {
        "role": "assistant",
        "content": "hello from llama-cpp"
      }
    }
  ],
  "usage": {
    "prompt_tokens": 5,
    "completion_tokens": 3,
    "total_tokens": 8
  }
}
```

### OpenAI SDK

```python
from openai import OpenAI

client = OpenAI(base_url="http://127.0.0.1:8000/v1", api_key="unused")
reply = client.chat.completions.create(
    model="local",  # the tier name
    messages=[{"role": "user", "content": "Say hello"}],
)
print(reply.choices[0].message.content)
```

Against the same fake upstream this prints `hello from llama-cpp`. Add `stream=True` to receive chunks.

### Limit and error behaviour

When every upstream is rate limited the client receives `429` with a `Retry-After` header; when all of them are cooling down, `503` with `Retry-After`; when every attempted upstream failed, `502`. These cases are covered by `tests/test_gateway.py`.

### Auto routing (`model: auto`)

When `routing` is configured, `GET /v1/models` includes `auto` and clients can send `"model": "auto"`:

1. Explicit prefixes configured under `routing.prefixes` (for example `!local` or `!cloud`) match at the start of the last user message and are stripped before forwarding.
2. Messages longer than `routing.long_chars` route to `routing.long_tier`.
3. If `routing.estimator` is set, the gateway sends a truncated prompt to the estimator tier with a strict `json_schema` response format (`kind` and `confidence`). On timeout, HTTP failure, invalid JSON, or `confidence < min_confidence`, it falls back to deterministic rules (code signals, reasoning cues, or `routing.default_tier`).

The chosen tier is returned in the `X-Gateway-Tier` header and recorded under `routing` in the journal. Covered by `tests/test_routing.py`.

### GPU occupancy check

When `gpu` is configured, requests targeting a tier with `local: true` run `nvidia-smi --query-compute-apps=pid,process_name,used_memory --format=csv,noheader,nounits` with a timeout and cache results for `cache_s` seconds. Processes listed in `allowed_processes` (matched by case-insensitive basename without `.exe`) or using less than `min_memory_mb` are ignored.

- If a foreign process is active: `on_busy: reject` returns `503` (`code: "gpu_busy"`) with `Retry-After`; `on_busy: fallback` forwards to `fallback_tier` (or the tier's `fallback`).
- If `nvidia-smi` is not installed on the host, the check disables itself with a warning and local requests proceed normally.

Covered by `tests/test_gpu.py`.

### Secrets filter

When `secrets_filter` is enabled, every request payload is scanned for common credential patterns (API keys, personal access tokens, PEM private keys, and Bearer authorization headers), skipping raw `base64` attachment blobs.

- If a match is found for a cloud tier (`local: false`): `on_match: reject` returns `400` (`code: "secret_detected"`), while `on_match: local` redirects the request to `local_tier`.
- Matched requests never fall back to cloud tiers (even if a local tier defines `fallback: cloud` or GPU `on_busy: fallback` points to a cloud tier), and only `secret_kinds` are written to the journal—never the secret text or prompt messages.

Covered by `tests/test_secrets_filter.py`.

## Limitations

- No authentication of its own: bind it to `127.0.0.1` or put it behind a reverse proxy.
- Only chat completions are proxied (no embeddings, no legacy completions).
- A streaming answer can fall back only before the first byte is sent. If the upstream breaks mid-stream, the client receives an error event followed by `[DONE]`.
- Limits and cooldowns live in memory and reset when the gateway restarts.
- Streamed answers are relayed as raw bytes, so token usage is journaled for non-streaming requests only.
- The journal is appended synchronously, one line per request.

## Tests

```bash
uv run pytest
```

The tests start fake upstream servers on free local ports; nothing leaves the machine.

## License

MIT

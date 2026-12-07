"""Detect potential secrets and credentials in outgoing chat payloads."""

from __future__ import annotations

import re
from dataclasses import dataclass
from typing import Any

_BASE64_VALUE_KEYS: frozenset[str] = frozenset({
    "file_data",
    "b64_json",
    "base64",
    "data",
})

_MEDIA_CONTEXT_NAMES: frozenset[str] = frozenset({
    "image_url",
    "image",
    "input_image",
    "file",
    "input_file",
    "input_audio",
    "audio",
})

_DATA_BASE64_PART_RE = re.compile(r"data:[^;,\s]*;base64,[A-Za-z0-9+/=]+", re.IGNORECASE)
_RAW_BASE64_BLOB_RE = re.compile(r"^[A-Za-z0-9+/]{40,}={0,2}$")

PATTERNS: tuple[tuple[str, re.Pattern[str]], ...] = (
    ("anthropic_api_key", re.compile(r"\bsk-ant-[A-Za-z0-9_-]{20,}\b")),
    ("openai_api_key", re.compile(r"\bsk-(?!ant-)[A-Za-z0-9_-]{20,}\b")),
    ("github_token", re.compile(r"\b(?:ghp|gho|ghs|ghu)_[A-Za-z0-9]{30,}\b|\bgithub_pat_[A-Za-z0-9_]{30,}\b")),
    ("aws_access_key", re.compile(r"\bAKIA[0-9A-Z]{16}\b")),
    ("google_api_key", re.compile(r"\bAIza[0-9A-Za-z_-]{35}\b")),
    ("slack_token", re.compile(r"\bxox[baprs]-[A-Za-z0-9-]{10,}\b")),
    ("private_key", re.compile(r"-----BEGIN [A-Z0-9 ]*PRIVATE KEY-----")),
    ("bearer_token", re.compile(r"\bAuthorization\s*:\s*Bearer\s+[A-Za-z0-9._~+/=-]{16,}", re.IGNORECASE)),
)


@dataclass(frozen=True)
class SecretMatch:
    """Detected secret kind and its JSON path (never stores matched text)."""

    kind: str
    path: str


def _is_base64_attachment(text: str, key_lower: str, in_media_context: bool) -> bool:
    if key_lower in ("file_data", "b64_json", "base64"):
        return bool(_RAW_BASE64_BLOB_RE.match(text.strip()))
    if in_media_context and key_lower in ("data", "content", "image", "audio", "file"):
        return bool(_RAW_BASE64_BLOB_RE.match(text.strip()))
    return False


def _match_kinds(text: str) -> list[str]:
    if not text:
        return []
    cleaned = _DATA_BASE64_PART_RE.sub("", text)
    if not cleaned:
        return []
    found: list[str] = []
    seen: set[str] = set()
    for kind, pattern in PATTERNS:
        if kind not in seen and pattern.search(cleaned):
            seen.add(kind)
            found.append(kind)
    return found


def _walk(
    node: Any,
    path: str,
    out: list[SecretMatch],
    *,
    key_lower: str = "",
    in_media_context: bool = False,
) -> None:
    if isinstance(node, str):
        if _is_base64_attachment(node, key_lower, in_media_context):
            return
        for kind in _match_kinds(node):
            out.append(SecretMatch(kind=kind, path=path or "$"))
    elif isinstance(node, list):
        for idx, item in enumerate(node):
            item_path = f"{path}[{idx}]" if path else f"[{idx}]"
            _walk(item, item_path, out, key_lower=key_lower, in_media_context=in_media_context)
    elif isinstance(node, dict):
        part_type = node.get("type")
        dict_is_media = in_media_context or (
            isinstance(part_type, str) and part_type.lower() in _MEDIA_CONTEXT_NAMES
        )
        for key, value in node.items():
            key_str = str(key)
            k_low = key_str.lower()
            key_kinds = _match_kinds(key_str)
            safe_segment = "<redacted>" if key_kinds else key_str
            child_path = f"{path}.{safe_segment}" if path else safe_segment
            for kind in key_kinds:
                out.append(SecretMatch(kind=kind, path=child_path))
            child_media = dict_is_media or (k_low in _MEDIA_CONTEXT_NAMES) or (k_low in _BASE64_VALUE_KEYS)
            _walk(
                value,
                child_path,
                out,
                key_lower=k_low,
                in_media_context=child_media,
            )


def scan_payload(payload: Any) -> list[SecretMatch]:
    """Scan a JSON request payload and return all detected secret matches."""
    matches: list[SecretMatch] = []
    if not isinstance(payload, (dict, list, str)):
        return matches
    _walk(payload, "", matches)
    return matches


def matched_kinds(matches: list[SecretMatch]) -> list[str]:
    """Return unique secret kinds in the order they were discovered."""
    seen: set[str] = set()
    kinds: list[str] = []
    for m in matches:
        if m.kind not in seen:
            seen.add(m.kind)
            kinds.append(m.kind)
    return kinds

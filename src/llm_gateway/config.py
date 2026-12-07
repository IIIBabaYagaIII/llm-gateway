"""Loading and validation of the gateway configuration."""

from __future__ import annotations

import os
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import yaml


class ConfigError(ValueError):
    """The configuration file is missing, malformed or inconsistent."""


@dataclass(frozen=True)
class Upstream:
    name: str
    tier: str
    base_url: str
    model: str
    api_key_env: str | None = None
    timeout_s: float = 60.0
    rpm: int | None = None
    rpd: int | None = None

    @property
    def chat_url(self) -> str:
        return f"{self.base_url}/chat/completions"

    def api_key(self) -> str | None:
        """The key is read from the environment on every call, never stored."""
        if not self.api_key_env:
            return None
        return os.environ.get(self.api_key_env) or None


@dataclass(frozen=True)
class Tier:
    name: str
    upstreams: tuple[Upstream, ...]
    fallback: str | None = None
    local: bool = False


@dataclass(frozen=True)
class EstimatorConfig:
    tier: str
    timeout_s: float = 5.0
    min_confidence: float = 0.6
    max_input_chars: int = 4000
    routes: dict[str, str] = field(default_factory=dict)


@dataclass(frozen=True)
class RoutingConfig:
    enabled: bool = True
    default_tier: str = ""
    long_tier: str | None = None
    long_chars: int = 4000
    code_tier: str | None = None
    reasoning_tier: str | None = None
    prefixes: dict[str, str] = field(default_factory=dict)
    estimator: EstimatorConfig | None = None


@dataclass(frozen=True)
class GpuConfig:
    enabled: bool = True
    on_busy: str = "reject"
    fallback_tier: str | None = None
    cache_s: float = 5.0
    timeout_s: float = 3.0
    min_memory_mb: int = 0
    allowed_processes: tuple[str, ...] = ()


@dataclass(frozen=True)
class SecretsFilterConfig:
    enabled: bool = True
    on_match: str = "reject"
    local_tier: str | None = None


@dataclass(frozen=True)
class Config:
    tiers: dict[str, Tier]
    default_tier: str
    host: str = "127.0.0.1"
    port: int = 8000
    cooldown_base_s: float = 5.0
    cooldown_max_s: float = 300.0
    journal_path: str | None = None
    journal_include_prompts: bool = False
    routing: RoutingConfig | None = None
    gpu: GpuConfig | None = None
    secrets_filter: SecretsFilterConfig | None = None
    upstream_names: tuple[str, ...] = field(default=(), repr=False)

    def chain(self, tier_name: str) -> list[Upstream]:
        """Upstreams in the order they are tried: the tier first, then its fallbacks."""
        result: list[Upstream] = []
        name: str | None = tier_name
        while name is not None:
            tier = self.tiers[name]
            result.extend(tier.upstreams)
            name = tier.fallback
        return result


def _section(data: Any, where: str, allowed: set[str], required: set[str] = frozenset()) -> dict:
    if not isinstance(data, dict):
        raise ConfigError(f"{where}: expected a mapping")
    unknown = set(data) - allowed
    if unknown:
        raise ConfigError(f"{where}: unknown keys: {', '.join(sorted(map(str, unknown)))}")
    missing = set(required) - set(data)
    if missing:
        raise ConfigError(f"{where}: missing keys: {', '.join(sorted(missing))}")
    return data


def _number(value: Any, where: str, *, integer: bool = False) -> float | int:
    kinds = int if integer else (int, float)
    if isinstance(value, bool) or not isinstance(value, kinds) or value <= 0:
        raise ConfigError(f"{where}: expected a positive {'integer' if integer else 'number'}")
    return value


def _text(value: Any, where: str) -> str:
    if not isinstance(value, str) or not value.strip():
        raise ConfigError(f"{where}: expected a non-empty string")
    return value.strip()


def _bool(value: Any, where: str) -> bool:
    if not isinstance(value, bool):
        raise ConfigError(f"{where}: expected true or false")
    return value


def _non_negative_int(value: Any, where: str) -> int:
    if isinstance(value, bool) or not isinstance(value, int) or value < 0:
        raise ConfigError(f"{where}: expected a non-negative integer")
    return value


def _tier_ref(value: Any, where: str, tiers: dict[str, Tier]) -> str:
    name = _text(value, where)
    if name not in tiers:
        raise ConfigError(f"{where}: unknown tier {name!r}")
    return name


def _parse_routing(raw: Any, tiers: dict[str, Tier], fallback_default: str) -> RoutingConfig:
    raw = _section(
        raw,
        "routing",
        {
            "enabled",
            "default_tier",
            "long_tier",
            "long_chars",
            "code_tier",
            "reasoning_tier",
            "prefixes",
            "estimator",
        },
    )
    enabled = _bool(raw.get("enabled", True), "routing.enabled")
    if enabled and "auto" in tiers:
        raise ConfigError("tiers: 'auto' is reserved when routing is enabled")

    default_tier = (
        _tier_ref(raw["default_tier"], "routing.default_tier", tiers)
        if raw.get("default_tier") is not None
        else fallback_default
    )
    long_tier = _tier_ref(raw["long_tier"], "routing.long_tier", tiers) if raw.get("long_tier") is not None else None
    code_tier = _tier_ref(raw["code_tier"], "routing.code_tier", tiers) if raw.get("code_tier") is not None else None
    reasoning_tier = (
        _tier_ref(raw["reasoning_tier"], "routing.reasoning_tier", tiers)
        if raw.get("reasoning_tier") is not None
        else None
    )
    long_chars = _number(raw.get("long_chars", 4000), "routing.long_chars", integer=True)

    raw_prefixes = raw.get("prefixes", {})
    if not isinstance(raw_prefixes, dict):
        raise ConfigError("routing.prefixes: expected a mapping")
    prefixes: dict[str, str] = {}
    for prefix_key, target_tier in raw_prefixes.items():
        prefix = _text(prefix_key, "routing.prefixes (key)")
        prefixes[prefix] = _tier_ref(target_tier, f"routing.prefixes.{prefix}", tiers)

    estimator: EstimatorConfig | None = None
    if raw.get("estimator") is not None:
        est_raw = _section(
            raw["estimator"],
            "routing.estimator",
            {"tier", "timeout_s", "min_confidence", "max_input_chars", "routes"},
            {"tier"},
        )
        est_tier = _tier_ref(est_raw["tier"], "routing.estimator.tier", tiers)
        est_timeout = float(_number(est_raw.get("timeout_s", 5), "routing.estimator.timeout_s"))
        min_conf = est_raw.get("min_confidence", 0.6)
        if isinstance(min_conf, bool) or not isinstance(min_conf, (int, float)) or not 0.0 <= min_conf <= 1.0:
            raise ConfigError("routing.estimator.min_confidence: expected a number between 0 and 1")
        max_input_chars = _number(
            est_raw.get("max_input_chars", 4000),
            "routing.estimator.max_input_chars",
            integer=True,
        )
        raw_routes = est_raw.get("routes", {})
        if not isinstance(raw_routes, dict):
            raise ConfigError("routing.estimator.routes: expected a mapping")
        allowed_kinds = {"chat", "summarize", "code", "reasoning"}
        est_routes: dict[str, str] = {}
        for kind_key, target_tier in raw_routes.items():
            kind = _text(kind_key, "routing.estimator.routes (key)")
            if kind not in allowed_kinds:
                raise ConfigError(f"routing.estimator.routes: unknown kind {kind!r}")
            est_routes[kind] = _tier_ref(target_tier, f"routing.estimator.routes.{kind}", tiers)
        estimator = EstimatorConfig(
            tier=est_tier,
            timeout_s=est_timeout,
            min_confidence=float(min_conf),
            max_input_chars=max_input_chars,
            routes=est_routes,
        )

    return RoutingConfig(
        enabled=enabled,
        default_tier=default_tier,
        long_tier=long_tier,
        long_chars=long_chars,
        code_tier=code_tier,
        reasoning_tier=reasoning_tier,
        prefixes=prefixes,
        estimator=estimator,
    )


def _parse_gpu(raw: Any, tiers: dict[str, Tier]) -> GpuConfig:
    raw = _section(
        raw,
        "gpu",
        {"enabled", "on_busy", "fallback_tier", "cache_s", "timeout_s", "min_memory_mb", "allowed_processes"},
    )
    enabled = _bool(raw.get("enabled", True), "gpu.enabled")
    on_busy = _text(raw.get("on_busy", "reject"), "gpu.on_busy")
    if on_busy not in ("reject", "fallback"):
        raise ConfigError("gpu.on_busy: expected 'reject' or 'fallback'")
    fallback_tier = (
        _tier_ref(raw["fallback_tier"], "gpu.fallback_tier", tiers)
        if raw.get("fallback_tier") is not None
        else None
    )
    cache_s = float(_number(raw.get("cache_s", 5), "gpu.cache_s"))
    timeout_s = float(_number(raw.get("timeout_s", 3), "gpu.timeout_s"))
    min_memory_mb = _non_negative_int(raw.get("min_memory_mb", 0), "gpu.min_memory_mb")
    raw_allowed = raw.get("allowed_processes", [])
    if not isinstance(raw_allowed, list):
        raise ConfigError("gpu.allowed_processes: expected a list")
    allowed_processes = tuple(_text(item, "gpu.allowed_processes[]") for item in raw_allowed)
    return GpuConfig(
        enabled=enabled,
        on_busy=on_busy,
        fallback_tier=fallback_tier,
        cache_s=cache_s,
        timeout_s=timeout_s,
        min_memory_mb=min_memory_mb,
        allowed_processes=allowed_processes,
    )


def _parse_secrets_filter(raw: Any, tiers: dict[str, Tier]) -> SecretsFilterConfig:
    raw = _section(raw, "secrets_filter", {"enabled", "on_match", "local_tier"})
    enabled = _bool(raw.get("enabled", True), "secrets_filter.enabled")
    on_match = _text(raw.get("on_match", "reject"), "secrets_filter.on_match")
    if on_match not in ("reject", "local"):
        raise ConfigError("secrets_filter.on_match: expected 'reject' or 'local'")
    local_tier = (
        _tier_ref(raw["local_tier"], "secrets_filter.local_tier", tiers)
        if raw.get("local_tier") is not None
        else None
    )
    if local_tier is not None and not tiers[local_tier].local:
        raise ConfigError(f"secrets_filter.local_tier: tier {local_tier!r} must have local: true")
    if enabled and on_match == "local" and local_tier is None:
        local_tier = next((name for name, tier in tiers.items() if tier.local), None)
        if local_tier is None:
            raise ConfigError("secrets_filter.local_tier: no tier with local: true found for on_match: local")
    return SecretsFilterConfig(enabled=enabled, on_match=on_match, local_tier=local_tier)


def _parse_upstream(raw: Any, tier: str) -> Upstream:
    where = f"tiers.{tier}.upstreams"
    raw = _section(
        raw,
        where,
        {"name", "base_url", "model", "api_key_env", "timeout_s", "rpm", "rpd"},
        {"name", "base_url", "model"},
    )
    name = _text(raw["name"], f"{where}.name")
    where = f"upstream {name!r}"
    base_url = _text(raw["base_url"], f"{where}.base_url").rstrip("/")
    if not base_url.startswith(("http://", "https://")):
        raise ConfigError(f"{where}.base_url: must start with http:// or https://")
    key_env = raw.get("api_key_env")
    return Upstream(
        name=name,
        tier=tier,
        base_url=base_url,
        model=_text(raw["model"], f"{where}.model"),
        api_key_env=_text(key_env, f"{where}.api_key_env") if key_env is not None else None,
        timeout_s=float(_number(raw.get("timeout_s", 60), f"{where}.timeout_s")),
        rpm=_number(raw["rpm"], f"{where}.rpm", integer=True) if "rpm" in raw else None,
        rpd=_number(raw["rpd"], f"{where}.rpd", integer=True) if "rpd" in raw else None,
    )


def parse_config(data: Any) -> Config:
    """Validate a parsed YAML document and build a Config."""
    data = _section(
        data,
        "config",
        {"host", "port", "default_tier", "cooldown", "journal", "routing", "gpu", "secrets_filter", "tiers"},
        {"tiers"},
    )
    cooldown = _section(data.get("cooldown", {}), "cooldown", {"base_s", "max_s"})
    base_s = float(_number(cooldown.get("base_s", 5), "cooldown.base_s"))
    max_s = float(_number(cooldown.get("max_s", 300), "cooldown.max_s"))
    if max_s < base_s:
        raise ConfigError("cooldown.max_s must not be smaller than cooldown.base_s")

    journal = _section(data.get("journal", {}), "journal", {"path", "include_prompts"})
    include = journal.get("include_prompts", False)
    if not isinstance(include, bool):
        raise ConfigError("journal.include_prompts: expected true or false")

    raw_tiers = data["tiers"]
    if not isinstance(raw_tiers, dict) or not raw_tiers:
        raise ConfigError("tiers: expected a non-empty mapping")

    tiers: dict[str, Tier] = {}
    seen: set[str] = set()
    for tier_name, raw in raw_tiers.items():
        tier_name = _text(tier_name, "tiers (name)")
        raw = _section(raw, f"tiers.{tier_name}", {"upstreams", "fallback", "local"}, {"upstreams"})
        items = raw["upstreams"]
        if not isinstance(items, list) or not items:
            raise ConfigError(f"tiers.{tier_name}.upstreams: expected a non-empty list")
        upstreams = tuple(_parse_upstream(item, tier_name) for item in items)
        for up in upstreams:
            if up.name in seen:
                raise ConfigError(f"duplicate upstream name {up.name!r}")
            seen.add(up.name)
        fallback = raw.get("fallback")
        is_local = _bool(raw.get("local", False), f"tiers.{tier_name}.local")
        tiers[tier_name] = Tier(
            tier_name,
            upstreams,
            _text(fallback, f"tiers.{tier_name}.fallback") if fallback is not None else None,
            local=is_local,
        )

    for tier in tiers.values():
        if tier.fallback is not None and tier.fallback not in tiers:
            raise ConfigError(f"tiers.{tier.name}.fallback: unknown tier {tier.fallback!r}")
        visited = {tier.name}
        nxt = tier.fallback
        while nxt is not None:
            if nxt in visited:
                raise ConfigError(f"tiers.{tier.name}: fallback cycle through {nxt!r}")
            visited.add(nxt)
            nxt = tiers[nxt].fallback

    default_tier = data.get("default_tier", next(iter(tiers)))
    if default_tier not in tiers:
        raise ConfigError(f"default_tier: unknown tier {default_tier!r}")

    port = data.get("port", 8000)
    if isinstance(port, bool) or not isinstance(port, int) or not 0 <= port <= 65535:
        raise ConfigError("port: expected an integer between 0 and 65535")

    routing = _parse_routing(data["routing"], tiers, default_tier) if data.get("routing") is not None else None
    gpu = _parse_gpu(data["gpu"], tiers) if data.get("gpu") is not None else None
    secrets_filter = (
        _parse_secrets_filter(data["secrets_filter"], tiers)
        if data.get("secrets_filter") is not None
        else None
    )

    journal_path = journal.get("path")
    return Config(
        tiers=tiers,
        default_tier=default_tier,
        host=_text(data.get("host", "127.0.0.1"), "host"),
        port=port,
        cooldown_base_s=base_s,
        cooldown_max_s=max_s,
        journal_path=_text(journal_path, "journal.path") if journal_path is not None else None,
        journal_include_prompts=include,
        routing=routing,
        gpu=gpu,
        secrets_filter=secrets_filter,
        upstream_names=tuple(sorted(seen)),
    )


def load_config(path: str | Path) -> Config:
    """Read a YAML file and validate it."""
    try:
        text = Path(path).read_text(encoding="utf-8")
    except OSError as exc:
        raise ConfigError(f"cannot read {path}: {exc.strerror or exc}") from exc
    try:
        data = yaml.safe_load(text)
    except yaml.YAMLError as exc:
        raise ConfigError(f"{path}: invalid YAML: {exc}") from exc
    return parse_config(data)

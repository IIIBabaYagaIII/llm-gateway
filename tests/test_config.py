from pathlib import Path

import pytest

from llm_gateway.config import ConfigError, load_config, parse_config

ROOT = Path(__file__).resolve().parent.parent


def minimal(**tier_extra):
    tier = {"upstreams": [{"name": "a", "base_url": "http://x/v1", "model": "m"}], **tier_extra}
    return {"tiers": {"t": tier}}


def test_example_config_is_valid():
    cfg = load_config(ROOT / "config.example.yaml")
    assert set(cfg.tiers) == {"local", "cloud"}
    assert cfg.tiers["local"].local is True
    assert cfg.default_tier == "local"
    assert [u.name for u in cfg.chain("local")] == ["llama-cpp", "cloud-primary"]
    assert cfg.tiers["cloud"].upstreams[0].rpm == 30
    assert cfg.routing is not None and cfg.routing.enabled is True
    assert cfg.routing.estimator is not None and cfg.routing.estimator.tier == "local"
    assert cfg.gpu is not None and cfg.gpu.on_busy == "reject"
    assert cfg.secrets_filter is not None and cfg.secrets_filter.on_match == "reject"


def test_defaults_and_url_normalisation():
    data = minimal()
    data["tiers"]["t"]["upstreams"][0]["base_url"] = "http://x/v1/"
    cfg = parse_config(data)
    up = cfg.tiers["t"].upstreams[0]
    assert up.chat_url == "http://x/v1/chat/completions"
    assert cfg.default_tier == "t"
    assert cfg.journal_path is None


def test_api_key_is_read_from_environment(monkeypatch):
    data = minimal()
    data["tiers"]["t"]["upstreams"][0]["api_key_env"] = "GW_TEST_KEY"
    up = parse_config(data).tiers["t"].upstreams[0]
    assert up.api_key() is None
    monkeypatch.setenv("GW_TEST_KEY", "secret")
    assert up.api_key() == "secret"


@pytest.mark.parametrize(
    "mutate, message",
    [
        (lambda d: d.update(bogus=1), "unknown keys"),
        (lambda d: d.update(tiers={}), "non-empty mapping"),
        (lambda d: d.update(default_tier="nope"), "unknown tier"),
        (lambda d: d.update(port="80"), "port"),
        (lambda d: d["tiers"]["t"].update(fallback="nope"), "unknown tier"),
        (lambda d: d["tiers"]["t"].update(fallback="t"), "cycle"),
        (lambda d: d["tiers"]["t"]["upstreams"][0].update(base_url="ftp://x"), "http"),
        (lambda d: d["tiers"]["t"]["upstreams"][0].update(rpm=0), "positive"),
        (lambda d: d["tiers"]["t"]["upstreams"][0].update(timeout_s=-1), "positive"),
        (lambda d: d["tiers"]["t"]["upstreams"][0].pop("model"), "missing keys"),
        (lambda d: d["tiers"]["t"]["upstreams"].append(dict(d["tiers"]["t"]["upstreams"][0])), "duplicate"),
        (lambda d: d.update(cooldown={"base_s": 10, "max_s": 1}), "max_s"),
        (lambda d: d["tiers"].update(auto={"upstreams": [{"name": "b", "base_url": "http://y/v1", "model": "m"}]}) or d.update(routing={"default_tier": "t"}), "reserved"),
        (lambda d: d.update(routing={"bogus": 1}), "unknown keys"),
        (lambda d: d.update(routing={"code_tier": "nope"}), "unknown tier"),
        (lambda d: d.update(routing={"estimator": {"tier": "t", "min_confidence": 1.5}}), "min_confidence"),
        (lambda d: d.update(routing={"estimator": {"tier": "t", "routes": {"bogus": "t"}}}), "unknown kind"),
        (lambda d: d.update(gpu={"on_busy": "ignore"}), "on_busy"),
        (lambda d: d.update(gpu={"fallback_tier": "nope"}), "unknown tier"),
        (lambda d: d.update(gpu={"min_memory_mb": -1}), "non-negative"),
        (lambda d: d.update(secrets_filter={"on_match": "mask"}), "on_match"),
        (lambda d: d.update(secrets_filter={"on_match": "local"}), "local: true"),
        (lambda d: d.update(secrets_filter={"on_match": "local", "local_tier": "t"}), "must have local: true"),
    ],
)
def test_bad_config_is_rejected(mutate, message):
    data = minimal()
    mutate(data)
    with pytest.raises(ConfigError, match=message):
        parse_config(data)


def test_missing_and_broken_files(tmp_path):
    with pytest.raises(ConfigError, match="cannot read"):
        load_config(tmp_path / "absent.yaml")
    broken = tmp_path / "broken.yaml"
    broken.write_text("tiers: [", encoding="utf-8")
    with pytest.raises(ConfigError, match="invalid YAML"):
        load_config(broken)

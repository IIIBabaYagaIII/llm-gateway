from pathlib import Path

import pytest

from llm_gateway.limits import Cooldown, RateLimiter
from llm_gateway.server import main

EXAMPLE = Path(__file__).resolve().parent.parent / "config.example.yaml"


def test_help_exits_cleanly(capsys):
    with pytest.raises(SystemExit) as exc:
        main(["--help"])
    assert exc.value.code == 0
    assert "--config" in capsys.readouterr().out


def test_check_prints_the_cascade_order(capsys):
    assert main(["--check", "--config", str(EXAMPLE)]) == 0
    out = capsys.readouterr().out.splitlines()
    assert out == ["local: llama-cpp -> cloud-primary", "cloud: cloud-primary"]


def test_bad_config_returns_2(tmp_path, capsys):
    bad = tmp_path / "bad.yaml"
    bad.write_text("tiers: {}\n", encoding="utf-8")
    assert main(["--check", "--config", str(bad)]) == 2
    assert "config error" in capsys.readouterr().err
    assert main(["--check", "--config", str(tmp_path / "none.yaml")]) == 2


def test_rate_limiter_window_arithmetic():
    lim = RateLimiter(rpm=2)
    assert lim.retry_after(0) == 0
    lim.record(0)
    lim.record(10)
    assert lim.retry_after(20) == 40
    assert lim.retry_after(60) == 0


def test_cooldown_sequence():
    cd = Cooldown(2, 7)
    assert [cd.fail(0), cd.fail(0), cd.fail(0)] == [2, 4, 7]
    cd.success()
    assert cd.remaining(0) == 0 and cd.fail(0) == 2

"""Request journal: one JSON line per request, without prompt text by default."""

from __future__ import annotations

import json
import logging
import time
from pathlib import Path
from typing import Any

log = logging.getLogger("llm_gateway")


class Journal:
    def __init__(self, path: str | None, include_prompts: bool = False) -> None:
        self.path = Path(path) if path else None
        self.include_prompts = include_prompts

    def write(self, record: dict[str, Any], messages: Any = None) -> None:
        """Append a record. A journal failure never breaks a request."""
        if self.path is None:
            return
        record = {"ts": round(time.time(), 3), **record}
        if self.include_prompts and messages is not None:
            record["messages"] = messages
        try:
            self.path.parent.mkdir(parents=True, exist_ok=True)
            with self.path.open("a", encoding="utf-8") as fh:
                fh.write(json.dumps(record, ensure_ascii=False) + "\n")
        except OSError as exc:
            log.warning("journal write failed: %s", exc)

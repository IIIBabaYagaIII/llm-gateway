"""Check whether the GPU is occupied by a foreign compute process via nvidia-smi."""

from __future__ import annotations

import asyncio
import logging
import shutil
import time
from collections.abc import Awaitable, Callable
from dataclasses import dataclass

from .config import GpuConfig

log = logging.getLogger("llm_gateway")

NVIDIA_SMI_ARGS = (
    "--query-compute-apps=pid,process_name,used_memory",
    "--format=csv,noheader,nounits",
)

Runner = Callable[[], Awaitable[tuple[int, str, str]]]


@dataclass(frozen=True)
class GpuProcess:
    pid: int
    name: str
    memory_mb: int | None


@dataclass(frozen=True)
class GpuStatus:
    busy: bool
    available: bool = True
    foreign_processes: tuple[str, ...] = ()
    error: str | None = None


def normalize_process_name(raw: str) -> str:
    """Normalize a process path or executable name for allowlist matching."""
    base = raw.strip().replace("\\", "/").rsplit("/", 1)[-1].lower()
    if base.endswith(".exe"):
        base = base[:-4]
    return base


def parse_nvidia_smi_processes(stdout: str) -> list[GpuProcess]:
    """Parse CSV lines returned by `nvidia-smi --query-compute-apps`."""
    processes: list[GpuProcess] = []
    for line in stdout.splitlines():
        text = line.strip()
        if not text:
            continue
        parts = [p.strip() for p in text.split(",")]
        if len(parts) < 3:
            raise ValueError(f"unexpected nvidia-smi output line: {text!r}")
        pid = int(parts[0])
        name = ",".join(parts[1:-1]).strip() if len(parts) > 3 else parts[1]
        mem_raw = parts[-1]
        try:
            memory_mb: int | None = int(mem_raw)
        except ValueError:
            memory_mb = None
        processes.append(GpuProcess(pid=pid, name=name, memory_mb=memory_mb))
    return processes


class GpuChecker:
    """Cached check for foreign GPU compute processes."""

    def __init__(
        self,
        config: GpuConfig,
        clock: Callable[[], float] = time.monotonic,
        runner: Runner | None = None,
    ) -> None:
        self.config = config
        self._clock = clock
        self._runner = runner
        self._allowed = frozenset(normalize_process_name(name) for name in config.allowed_processes)
        self._disabled = False
        self._last_status: GpuStatus | None = None
        self._last_checked_at: float | None = None

    @property
    def last_status(self) -> GpuStatus | None:
        return self._last_status

    async def _run_nvidia_smi(self) -> tuple[int, str, str]:
        if self._runner is not None:
            return await asyncio.wait_for(self._runner(), timeout=self.config.timeout_s)

        exe = shutil.which("nvidia-smi")
        if not exe:
            raise FileNotFoundError("nvidia-smi not found in PATH")

        proc = await asyncio.create_subprocess_exec(
            exe,
            *NVIDIA_SMI_ARGS,
            stdout=asyncio.subprocess.PIPE,
            stderr=asyncio.subprocess.PIPE,
        )
        try:
            stdout_b, stderr_b = await asyncio.wait_for(proc.communicate(), timeout=self.config.timeout_s)
        except (asyncio.TimeoutError, TimeoutError):
            try:
                proc.kill()
                await proc.wait()
            except Exception:
                pass
            raise TimeoutError(f"nvidia-smi timed out after {self.config.timeout_s:g} s")

        return (
            proc.returncode or 0,
            stdout_b.decode("utf-8", errors="replace"),
            stderr_b.decode("utf-8", errors="replace"),
        )

    async def check(self) -> GpuStatus:
        """Return cached or fresh GPU occupancy status."""
        if self._disabled and self._last_status is not None:
            return self._last_status

        now = self._clock()
        if (
            self._last_status is not None
            and self._last_checked_at is not None
            and (now - self._last_checked_at) < self.config.cache_s
        ):
            return self._last_status

        try:
            returncode, stdout, stderr = await self._run_nvidia_smi()
            if returncode != 0:
                log.warning("nvidia-smi exited with code %d: %s", returncode, stderr.strip())
                status = GpuStatus(busy=False, available=True, error=f"exit {returncode}")
            else:
                processes = parse_nvidia_smi_processes(stdout)
                foreign: list[str] = []
                seen: set[str] = set()
                for proc in processes:
                    if normalize_process_name(proc.name) in self._allowed:
                        continue
                    if proc.memory_mb is not None and proc.memory_mb < self.config.min_memory_mb:
                        continue
                    base = proc.name.strip().replace("\\", "/").rsplit("/", 1)[-1]
                    if base not in seen:
                        seen.add(base)
                        foreign.append(base)
                status = GpuStatus(busy=bool(foreign), available=True, foreign_processes=tuple(foreign))
        except FileNotFoundError:
            log.warning("nvidia-smi not found; disabling GPU occupancy check")
            self._disabled = True
            status = GpuStatus(busy=False, available=False, error="nvidia-smi not found")
        except (asyncio.TimeoutError, TimeoutError):
            log.warning("nvidia-smi timed out after %g s", self.config.timeout_s)
            status = GpuStatus(busy=False, available=True, error="timeout")
        except ValueError as exc:
            log.warning("failed to parse nvidia-smi output: %s", exc)
            status = GpuStatus(busy=False, available=True, error="parse_error")

        self._last_status = status
        self._last_checked_at = now
        return status

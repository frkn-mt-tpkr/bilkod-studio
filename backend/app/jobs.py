"""Thread-safe enhance job registry: real-time progress (`/api/enhance-progress`) and cancellation
(`/api/enhance-cancel`).

The enhancement pipeline runs inside a worker thread; it periodically calls `JobProgress.update()` /
`JobProgress.check_cancelled()` between tiles/strips. A cancelled job raises `EnhanceCancelledError`,
which unwinds the worker immediately so its CPU time and RAM are released.
"""

from __future__ import annotations

import threading
import time
from collections import OrderedDict
from typing import Optional

MAX_TRACKED_JOBS = 64
VALID_STATUSES = ("queued", "running", "done", "cancelled", "error", "unknown")


class EnhanceCancelledError(Exception):
    """Raised inside the worker thread when the client cancelled the job."""


class JobRegistry:
    """Bounded (last 64 jobs) thread-safe progress dictionary."""

    def __init__(self, max_jobs: int = MAX_TRACKED_JOBS) -> None:
        self._lock = threading.Lock()
        self._jobs: "OrderedDict[str, dict]" = OrderedDict()
        self._cancelled: "OrderedDict[str, float]" = OrderedDict()
        self._max = max_jobs

    def _trim(self) -> None:
        while len(self._jobs) > self._max:
            self._jobs.popitem(last=False)
        while len(self._cancelled) > self._max:
            self._cancelled.popitem(last=False)

    def register(self, job_id: str) -> None:
        if not job_id:
            return
        with self._lock:
            status = "cancelled" if job_id in self._cancelled else "queued"
            self._jobs[job_id] = {
                "job_id": job_id,
                "status": status,
                "pct": 0,
                "stage": "İptal edildi." if status == "cancelled" else "Sırada bekleniyor...",
                "tile_done": 0,
                "tile_total": 0,
                "updated": time.time(),
            }
            self._jobs.move_to_end(job_id)
            self._trim()

    def update(
        self,
        job_id: str,
        *,
        status: Optional[str] = None,
        pct: Optional[float] = None,
        stage: Optional[str] = None,
        tile_done: Optional[int] = None,
        tile_total: Optional[int] = None,
    ) -> None:
        if not job_id:
            return
        with self._lock:
            entry = self._jobs.get(job_id)
            if entry is None:
                return
            # Terminal states are sticky (a late progress tick must not resurrect a cancelled job)
            if entry["status"] in ("cancelled", "done", "error") and status is None:
                return
            if status is not None:
                entry["status"] = status
            if pct is not None:
                new_pct = int(max(0, min(100, round(float(pct)))))
                # Monotonic progress while running (never jumps backwards in the UI)
                entry["pct"] = max(entry["pct"], new_pct) if entry["status"] == "running" else new_pct
            if stage is not None:
                entry["stage"] = stage
            if tile_done is not None:
                entry["tile_done"] = int(tile_done)
            if tile_total is not None:
                entry["tile_total"] = int(tile_total)
            entry["updated"] = time.time()

    def cancel_abandoned(self, waiting_job_id: str, silent_seconds: float) -> int:
        """
        Cancel running jobs whose page stopped asking for progress (tab reloaded or closed). Only called while
        another job is waiting for the engine, so a lone long job is never touched.
        """
        now = time.time()
        with self._lock:
            stale = [
                jid
                for jid, e in self._jobs.items()
                if jid != waiting_job_id and e["status"] == "running" and e.get("seen") and now - e["seen"] > silent_seconds
            ]
        for jid in stale:
            self.cancel(jid)
        return len(stale)

    def get(self, job_id: str) -> dict:
        with self._lock:
            entry = self._jobs.get(job_id) if job_id else None
            if entry is not None:
                entry["seen"] = time.time()  # the page that owns this job is still there
            if entry is None:
                if job_id and job_id in self._cancelled:
                    return {
                        "job_id": job_id,
                        "status": "cancelled",
                        "pct": 0,
                        "stage": "İptal edildi.",
                        "tile_done": 0,
                        "tile_total": 0,
                    }
                return {
                    "job_id": job_id,
                    "status": "unknown",
                    "pct": 0,
                    "stage": "",
                    "tile_done": 0,
                    "tile_total": 0,
                }
            return {k: entry[k] for k in ("job_id", "status", "pct", "stage", "tile_done", "tile_total")}

    def cancel(self, job_id: str) -> None:
        """Mark a job cancelled. Works even before the upload arrived (pre-emptive cancel)."""
        if not job_id:
            return
        with self._lock:
            self._cancelled[job_id] = time.time()
            self._cancelled.move_to_end(job_id)
            entry = self._jobs.get(job_id)
            if entry is not None and entry["status"] in ("queued", "running"):
                entry["status"] = "cancelled"
                entry["stage"] = "İptal edildi."
                entry["updated"] = time.time()
            self._trim()

    def is_cancelled(self, job_id: str) -> bool:
        if not job_id:
            return False
        with self._lock:
            return job_id in self._cancelled


job_registry = JobRegistry()


class JobProgress:
    """Per-request progress handle passed down the pipeline (no-op when `job_id` is empty)."""

    def __init__(self, job_id: str = "", registry: JobRegistry = job_registry) -> None:
        self.job_id = (job_id or "").strip()[:128]
        self._reg = registry
        self._last_push = 0.0

    @property
    def active(self) -> bool:
        return bool(self.job_id)

    def check_cancelled(self) -> None:
        if self.job_id and self._reg.is_cancelled(self.job_id):
            raise EnhanceCancelledError(f"İşlem iptal edildi ({self.job_id}).")

    def update(
        self,
        pct: Optional[float] = None,
        stage: Optional[str] = None,
        tile_done: Optional[int] = None,
        tile_total: Optional[int] = None,
        status: Optional[str] = None,
    ) -> None:
        if not self.job_id:
            return
        self._reg.update(
            self.job_id, status=status, pct=pct, stage=stage, tile_done=tile_done, tile_total=tile_total
        )

    def tick(self) -> None:
        """Cancellation checkpoint to call between tiles/strips."""
        self.check_cancelled()


class SubProgress:
    """Maps a local fraction [0, 1] of a sub-stage onto a global [pct0, pct1] range."""

    def __init__(self, parent: Optional[JobProgress], pct0: float, pct1: float, stage_fmt: str) -> None:
        self.parent = parent
        self.pct0 = float(pct0)
        self.pct1 = float(pct1)
        self.stage_fmt = stage_fmt
        self.done = 0
        self.total = 0

    def set_total(self, total: int) -> None:
        self.total = max(0, int(total))
        self.done = 0
        self._push()

    def step(self, n: int = 1) -> None:
        self.done += n
        self._push()

    def check_cancelled(self) -> None:
        if self.parent is not None:
            self.parent.check_cancelled()

    def _push(self) -> None:
        if self.parent is None or not self.parent.active:
            return
        frac = (self.done / self.total) if self.total > 0 else 0.0
        frac = max(0.0, min(1.0, frac))
        try:
            stage = self.stage_fmt.format(done=min(self.done, self.total), total=self.total)
        except (KeyError, IndexError, ValueError):
            stage = self.stage_fmt
        self.parent.update(
            pct=self.pct0 + (self.pct1 - self.pct0) * frac,
            stage=stage,
            tile_done=min(self.done, self.total),
            tile_total=self.total,
        )

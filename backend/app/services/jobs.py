"""
Render job state, so the client can watch real work instead of a fake timer.

Before this, POST /process ran the whole render synchronously inside the async
endpoint. Two consequences:

  1. It blocked the event loop for the entire render — every other request,
     including health checks, waited behind it.
  2. The client had no information at all until the render finished, which is
     why the UI previously invented stage names from a stopwatch.

Now the render runs in a worker thread and reports genuine counters as it goes:
which frame it is on, how many features the analyser is holding, how many
points the effect tracker has alive. Everything the progress UI displays comes
from here, measured, or it is not displayed.
"""

import threading
import time
from dataclasses import dataclass, field
from typing import Any, Literal

JobStatus = Literal["queued", "running", "done", "error"]

# Phases are coarse and real: each is set by the pipeline when it genuinely
# enters that stage. There is no interpolation between them.
JobPhase = Literal["queued", "preparing", "analysing_audio", "rendering", "encoding", "done", "error"]


@dataclass
class JobState:
    job_id: str
    status: JobStatus = "queued"
    phase: JobPhase = "queued"
    started_at: float = field(default_factory=time.time)
    finished_at: float | None = None

    # Real render counters. None means "not known yet", never 0-as-placeholder.
    frame: int | None = None
    total_frames: int | None = None
    tracks_active: int | None = None
    features_held: int | None = None

    result: dict[str, Any] | None = None
    error: str | None = None

    def to_dict(self) -> dict:
        elapsed = (self.finished_at or time.time()) - self.started_at
        payload: dict[str, Any] = {
            "job_id": self.job_id,
            "status": self.status,
            "phase": self.phase,
            "elapsed_seconds": round(elapsed, 2),
            "frame": self.frame,
            "total_frames": self.total_frames,
            "tracks_active": self.tracks_active,
            "features_held": self.features_held,
        }
        if self.status == "done":
            payload["result"] = self.result
        if self.status == "error":
            payload["detail"] = self.error
        return payload


class JobRegistry:
    """Thread-safe store for in-flight and recently finished renders."""

    def __init__(self, retain_seconds: int = 60 * 60):
        self._jobs: dict[str, JobState] = {}
        self._lock = threading.Lock()
        self._retain_seconds = retain_seconds

    def create(self, job_id: str) -> JobState:
        with self._lock:
            state = JobState(job_id=job_id)
            self._jobs[job_id] = state
            return state

    def get(self, job_id: str) -> JobState | None:
        with self._lock:
            return self._jobs.get(job_id)

    def update(self, job_id: str, **fields: Any) -> None:
        with self._lock:
            state = self._jobs.get(job_id)
            if state is None:
                return
            for key, value in fields.items():
                setattr(state, key, value)

    def finish(self, job_id: str, result: dict) -> None:
        with self._lock:
            state = self._jobs.get(job_id)
            if state is None:
                return
            state.status = "done"
            state.phase = "done"
            state.result = result
            state.finished_at = time.time()

    def fail(self, job_id: str, detail: str) -> None:
        with self._lock:
            state = self._jobs.get(job_id)
            if state is None:
                return
            state.status = "error"
            state.phase = "error"
            state.error = detail
            state.finished_at = time.time()

    def sweep(self) -> int:
        """Drop finished jobs we no longer need to answer questions about."""
        cutoff = time.time() - self._retain_seconds
        removed = 0
        with self._lock:
            for job_id, state in list(self._jobs.items()):
                if state.finished_at and state.finished_at < cutoff:
                    del self._jobs[job_id]
                    removed += 1
        return removed


registry = JobRegistry()

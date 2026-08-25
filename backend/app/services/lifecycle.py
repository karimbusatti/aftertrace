"""
Server-side lifecycle for temporary trace files.

The product promises that footage does not persist. Previously that promise
rested entirely on the browser calling DELETE /cleanup/{job_id}, which nothing
ever did — so files sat in the temp directory until the process restarted.

This module makes the promise real and, just as importantly, checkable:

  - every job gets a hard expiry timestamp at creation
  - a background sweeper deletes expired files whether or not the user returns
  - deletion is verified by re-checking the filesystem, never assumed
  - the API can report exactly how long a server copy has left

A closed browser tab, a crashed render, an abandoned page: all still expire.
"""

import asyncio
import time
from dataclasses import dataclass
from pathlib import Path

# How long a finished trace may live on the server before it is swept.
TRACE_TTL_SECONDS = 30 * 60  # 30 minutes
# How often the sweeper wakes up.
SWEEP_INTERVAL_SECONDS = 60


@dataclass
class DeletionReport:
    """Result of attempting to destroy a job's files, verified on disk."""
    job_id: str
    deleted: list[str]
    failed: list[str]

    @property
    def verified(self) -> bool:
        """True only when nothing for this job remains on disk."""
        return not self.failed

    def to_dict(self) -> dict:
        return {
            "job_id": self.job_id,
            "deleted": self.deleted,
            "failed": self.failed,
            # Named so the frontend cannot mistake intent for confirmation.
            "verified_removed_from_server": self.verified,
        }


class TraceLifecycle:
    """Tracks expiry for temp files and sweeps them regardless of client behaviour."""

    def __init__(self, temp_dir: Path, ttl_seconds: int = TRACE_TTL_SECONDS):
        self.temp_dir = temp_dir
        self.ttl_seconds = ttl_seconds
        self._expiry: dict[str, float] = {}
        self._task: asyncio.Task | None = None

    # -- registration -----------------------------------------------------

    def register(self, job_id: str) -> float:
        """Start the clock for a job. Returns its absolute expiry time."""
        expires_at = time.time() + self.ttl_seconds
        self._expiry[job_id] = expires_at
        return expires_at

    def expires_at(self, job_id: str) -> float | None:
        return self._expiry.get(job_id)

    def seconds_remaining(self, job_id: str) -> int | None:
        """Whole seconds until expiry, or None if this job is not tracked."""
        expires_at = self._expiry.get(job_id)
        if expires_at is None:
            return None
        return max(0, int(round(expires_at - time.time())))

    # -- deletion ---------------------------------------------------------

    def job_files(self, job_id: str) -> list[Path]:
        """Every file currently on disk belonging to this job."""
        return sorted(self.temp_dir.glob(f"{job_id}_*"))

    def destroy(self, job_id: str) -> DeletionReport:
        """
        Delete every file for a job and VERIFY the deletion by re-checking disk.

        We report what actually happened rather than assuming success, because
        the UI makes a factual claim based on this result.
        """
        deleted: list[str] = []
        failed: list[str] = []

        for path in self.job_files(job_id):
            try:
                path.unlink(missing_ok=True)
            except OSError:
                pass
            # Verify rather than trust the call above.
            if path.exists():
                failed.append(path.name)
            else:
                deleted.append(path.name)

        self._expiry.pop(job_id, None)
        return DeletionReport(job_id=job_id, deleted=deleted, failed=failed)

    def sweep_expired(self) -> int:
        """
        Delete files for all expired jobs. Returns the number of files removed.

        Also catches orphans: any file older than the TTL whose job was never
        registered (e.g. written by a process that died mid-render).
        """
        now = time.time()
        removed = 0

        for job_id, expires_at in list(self._expiry.items()):
            if now >= expires_at:
                removed += len(self.destroy(job_id).deleted)

        if self.temp_dir.exists():
            cutoff = now - self.ttl_seconds
            for path in self.temp_dir.iterdir():
                if not path.is_file():
                    continue
                try:
                    if path.stat().st_mtime < cutoff:
                        path.unlink(missing_ok=True)
                        if not path.exists():
                            removed += 1
                except OSError:
                    continue

        return removed

    # -- background task --------------------------------------------------

    async def _run(self) -> None:
        while True:
            try:
                await asyncio.sleep(SWEEP_INTERVAL_SECONDS)
                removed = await asyncio.to_thread(self.sweep_expired)
                if removed:
                    print(f"[lifecycle] swept {removed} expired file(s)")
            except asyncio.CancelledError:
                raise
            except Exception as exc:  # never let the sweeper die silently
                print(f"[lifecycle] sweep error: {exc}")

    def start(self) -> None:
        if self._task is None or self._task.done():
            self._task = asyncio.create_task(self._run())

    async def stop(self) -> None:
        if self._task and not self._task.done():
            self._task.cancel()
            try:
                await self._task
            except asyncio.CancelledError:
                pass

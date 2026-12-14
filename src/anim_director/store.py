"""Job filesystem store: registry, artifact hashing, per-job mutation lock."""
import json
import os
import re
import time
import uuid
from contextlib import contextmanager
from pathlib import Path

from .config import Settings
from .utils import now_iso, sha256_file, write_json

REGISTRY = "registry.json"


class JobStore:
    def __init__(self, settings: Settings):
        self.settings = settings
        self.jobs_dir: Path = Path(settings.jobs_dir)
        self.jobs_dir.mkdir(parents=True, exist_ok=True)

    # ---------- registry ----------
    @property
    def registry_path(self) -> Path:
        return self.jobs_dir / REGISTRY

    def _load_registry(self) -> dict:
        if self.registry_path.exists():
            return json.loads(self.registry_path.read_text(encoding="utf-8"))
        return {"jobs": {}}

    def registry(self) -> dict:
        return self._load_registry()

    def _save_registry(self, reg: dict) -> None:
        write_json(self.registry_path, reg)

    def register(self, job_id: str, **fields) -> None:
        reg = self._load_registry()
        entry = reg["jobs"].get(job_id, {"created": now_iso()})
        entry.update(fields)
        entry.setdefault("topic", "")
        entry["job_id"] = job_id
        entry["updated"] = now_iso()
        reg["jobs"][job_id] = entry
        self._save_registry(reg)

    def list_jobs(self) -> list[dict]:
        reg = self._load_registry()
        return sorted(reg["jobs"].values(), key=lambda e: e.get("updated", ""), reverse=True)

    # ---------- paths ----------
    def _valid(self, job_id: str) -> bool:
        return bool(re.fullmatch(r"[0-9a-f]{10}", job_id))

    def dir(self, job_id: str) -> Path:
        if not self._valid(job_id):
            raise ValueError(f"invalid job id {job_id!r}")
        return self.jobs_dir / job_id

    def artifacts_dir(self, job_id: str) -> Path:
        return self.dir(job_id) / "artifacts"

    def checkpoint_path(self, job_id: str) -> Path:
        return self.dir(job_id) / self.settings.db_filename

    def state_path(self, job_id: str) -> Path:
        return self.dir(job_id) / "state.json"

    def artifact_path(self, job_id: str, name: str) -> Path:
        if not re.fullmatch(r"[a-z0-9_.]+", name):
            raise ValueError(f"invalid artifact name {name!r}")
        return self.artifacts_dir(job_id) / name

    def exists(self, job_id: str) -> bool:
        return self._valid(job_id) and self.state_path(job_id).exists()

    # ---------- state mirror ----------
    def create(self, topic: str, tiny: bool = False, style: dict | None = None,
               auto: str | None = None) -> str:
        job_id = uuid.uuid4().hex[:10]
        d = self.dir(job_id)
        (d / "artifacts").mkdir(parents=True)
        self.register(job_id, topic=topic, tiny=tiny, status="created",
                      auto_approve=(auto.strip() if auto and auto.strip() else None))
        return job_id

    def save_state(self, job_id: str, state: dict) -> None:
        write_json(self.state_path(job_id), state)
        statuses = state.get("stage_statuses", {})
        from .utils import STAGE_ORDER
        current = next((s for s in STAGE_ORDER
                        if statuses.get(s) not in (None, "approved", "skipped")), None)
        status = "finished" if state.get("finished") else ("review" if state.get("review") else "running")
        self.register(job_id, status=status, stage=current,
                      topic=state.get("topic"), tiny=state.get("tiny", False),
                      error=state.get("error"))

    def load_state(self, job_id: str) -> dict:
        return json.loads(self.state_path(job_id).read_text(encoding="utf-8"))

    def is_locked(self, job_id: str) -> bool:
        p = self.dir(job_id) / ".lock"
        if not p.exists():
            return False
        return (time.time() - p.stat().st_mtime) < self.settings.lock_stale_seconds

    # ---------- artifacts ----------
    def record_artifact(self, state: dict, name: str, path: Path) -> dict:
        """Return the artifacts-dict entry for a freshly produced file."""
        from . import telemetry
        prev = (state.get("artifacts") or {}).get(name, {})
        try:
            size = path.stat().st_size
        except OSError:
            size = None
        telemetry.log_event("artifact", name=name, bytes=size)
        return {"path": str(path), "sha256": sha256_file(path),
                "revision": prev.get("revision", 0) + 1}

    def artifact_changed(self, job_id: str, state: dict, name: str) -> bool:
        entry = (state.get("artifacts") or {}).get(name)
        if not entry:
            return False
        p = Path(entry["path"])
        if not p.exists():
            return False
        return sha256_file(p) != entry["sha256"]

    # ---------- mutation lock ----------
    @contextmanager
    def lock(self, job_id: str):
        lock_path = self.dir(job_id) / ".lock"
        stale = self.settings.lock_stale_seconds
        while True:
            try:
                fd = os.open(lock_path, os.O_CREAT | os.O_EXCL | os.O_WRONLY)
                os.write(fd, str(os.getpid()).encode())
                os.close(fd)
                break
            except FileExistsError:
                age = time.time() - lock_path.stat().st_mtime
                if age > stale:
                    lock_path.unlink(missing_ok=True)
                    continue
                raise RuntimeError(
                    f"job {job_id} is busy (lock held {int(age)}s; stale after {stale}s). "
                    f"Another CLI/web process is mutating it.")
        try:
            yield
        finally:
            lock_path.unlink(missing_ok=True)

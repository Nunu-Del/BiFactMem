from __future__ import annotations

import hashlib
import json
import os
import socket
import uuid
from pathlib import Path
from typing import Any


PROJECT_ROOT = Path(__file__).resolve().parents[2]
EXPERIMENT_DIR = Path(__file__).resolve().parent
PROTOCOL_VERSION = "posthoc_complete_cot_v1"


def load_json(path: Path) -> Any:
    with Path(path).open(encoding="utf-8") as handle:
        return json.load(handle)


def atomic_json(data: Any, path: Path) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_name(f".{path.name}.{os.getpid()}.{uuid.uuid4().hex}.tmp")
    try:
        with temp.open("w", encoding="utf-8", newline="\n") as handle:
            json.dump(data, handle, ensure_ascii=False, indent=2, allow_nan=False)
            handle.write("\n")
        os.replace(temp, path)
    finally:
        if temp.exists():
            temp.unlink()


def digest(value: Any) -> str:
    content = json.dumps(value, ensure_ascii=False, sort_keys=True, allow_nan=False)
    return hashlib.sha256(content.encode("utf-8")).hexdigest()


def file_digest(path: Path) -> str:
    result = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            result.update(block)
    return result.hexdigest()


def implementation_digest() -> str:
    return digest({p.name: file_digest(p) for p in sorted(EXPERIMENT_DIR.glob("*.py"))})


class RunLock:
    """One writer per output directory; recover only a dead same-host Unix PID."""

    def __init__(self, run_dir: Path):
        self.path = Path(run_dir) / ".writer.lock"
        self.token = uuid.uuid4().hex

    def __enter__(self):
        self.path.parent.mkdir(parents=True, exist_ok=True)
        for attempt in range(2):
            try:
                fd = os.open(str(self.path), os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600)
            except FileExistsError:
                try:
                    existing = load_json(self.path)
                except (ValueError, FileNotFoundError) as exc:
                    raise RuntimeError(f"Writer lock is being initialized/recovered: {self.path}. Retry after the other process exits.") from exc
                recover = False
                if os.name == "posix" and existing.get("host") == socket.gethostname():
                    pid = int(existing.get("pid", 0))
                    if pid > 0:
                        try:
                            os.kill(pid, 0)
                        except ProcessLookupError:
                            recover = True
                        except PermissionError:
                            pass
                if recover and attempt == 0:
                    recovery_path = self.path.with_suffix(".recovery")
                    try:
                        recovery_fd = os.open(str(recovery_path), os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600)
                    except FileExistsError as exc:
                        raise RuntimeError(f"Another process is recovering {self.path}; retry shortly.") from exc
                    try:
                        if self.path.exists() and load_json(self.path) == existing:
                            self.path.unlink()
                    finally:
                        os.close(recovery_fd)
                        recovery_path.unlink()
                    continue
                raise RuntimeError(f"Another writer owns {self.path}: {existing}")
            with os.fdopen(fd, "w", encoding="utf-8") as handle:
                json.dump({"pid": os.getpid(), "host": socket.gethostname(), "token": self.token}, handle)
            return self
        raise RuntimeError(f"Could not acquire {self.path}")

    def __exit__(self, *_):
        if self.path.exists() and load_json(self.path).get("token") == self.token:
            self.path.unlink()


def freeze_json(path: Path, value: Any) -> None:
    if path.exists() and load_json(path) != value:
        raise RuntimeError(
            f"Frozen configuration/input changed: {path}. "
            "Use the original settings to resume, or a new output directory."
        )
    if not path.exists():
        atomic_json(value, path)

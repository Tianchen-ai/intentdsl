"""Persistent disk cache for compiled artifacts and autotuned row winners."""

import fcntl
import hashlib
import json
import os
from pathlib import Path
import re
import shutil
import uuid

DEFAULT_CACHE_MAX_BYTES = 4 * 1024**3

_TRUE_STRINGS = frozenset({"1", "true", "yes", "y", "on"})
_FALSE_STRINGS = frozenset({"0", "false", "no", "n", "off", ""})


def always_compile() -> bool:
    """Return True when `INTENT_ALWAYS_COMPILE` skips cache reads (modeled after `TRITON_ALWAYS_COMPILE`)."""
    raw = os.environ.get("INTENT_ALWAYS_COMPILE")
    if raw is None:
        return False
    norm = raw.strip().lower()
    if norm in _TRUE_STRINGS:
        return True
    if norm in _FALSE_STRINGS:
        return False
    raise ValueError(
        f"invalid INTENT_ALWAYS_COMPILE={raw!r}; expected 0/1/true/false"
    )

_SIZE_UNITS = {
    "": 1,
    "b": 1,
    "k": 1024,
    "kb": 1024,
    "kib": 1024,
    "m": 1024**2,
    "mb": 1024**2,
    "mib": 1024**2,
    "g": 1024**3,
    "gb": 1024**3,
    "gib": 1024**3,
    "t": 1024**4,
    "tb": 1024**4,
    "tib": 1024**4,
}
_SIZE_RE = re.compile(r"^\s*(\d+(?:\.\d+)?)\s*([a-zA-Z]*)\s*$")


def parse_byte_size(raw: str | int | None, default: int | None) -> int | None:
    if raw is None:
        return default
    if isinstance(raw, int):
        return None if raw <= 0 else raw
    text = str(raw).strip()
    if not text:
        return default
    if text.lower() in {"0", "-1", "none", "off", "false", "unlimited", "inf"}:
        return None
    match = _SIZE_RE.match(text)
    if not match:
        raise ValueError(f"invalid cache size specification: {raw!r}")
    amount = float(match.group(1))
    unit = match.group(2).lower()
    if unit not in _SIZE_UNITS:
        raise ValueError(f"unsupported byte size unit in {raw!r}")
    limit = int(amount * _SIZE_UNITS[unit])
    return None if limit <= 0 else limit


def cache_root() -> Path:
    env_dir = os.environ.get("INTENT_CACHE_DIR", "").strip()
    if env_dir:
        return Path(env_dir)
    xdg = os.environ.get("XDG_CACHE_HOME", "").strip()
    if xdg:
        return Path(xdg) / "intentdsl"
    return Path.home() / ".cache" / "intentdsl"


def cache_max_bytes() -> int | None:
    raw = os.environ.get("INTENT_CACHE_MAX_SIZE")
    if raw is None or not raw.strip():
        raw = os.environ.get("INTENT_CACHE_MAX_BYTES")
    return parse_byte_size(raw, DEFAULT_CACHE_MAX_BYTES)


def touch_cache_entry(entry_dir: str | os.PathLike) -> None:
    try:
        os.utime(entry_dir, None)
    except OSError:
        pass


def publish_cache_dir(stage: Path, target: Path) -> None:
    """Atomically publish `stage` at `target`, overwriting any existing directory in place."""
    if target.exists() or target.is_symlink():
        old = target.parent / f".evict.{os.getpid()}.{uuid.uuid4().hex[:8]}"
        os.replace(target, old)
        try:
            os.replace(stage, target)
        finally:
            shutil.rmtree(old, ignore_errors=True)
    else:
        os.replace(stage, target)
    touch_cache_entry(target)


def _tree_bytes(directory: str | os.PathLike) -> int:
    total = 0
    try:
        with os.scandir(directory) as it:
            for item in it:
                if item.name.startswith(("tmp.", ".evict.")):
                    continue
                try:
                    if item.is_dir(follow_symlinks=False):
                        total += _tree_bytes(item.path)
                    elif item.is_file(follow_symlinks=False):
                        total += item.stat(follow_symlinks=False).st_size
                except OSError:
                    continue
    except OSError:
        return 0
    return total


def _evict_entry(entry: Path, lock_path: Path) -> bool:
    lock_handle = None
    try:
        if lock_path.exists():
            lock_handle = lock_path.open("a+")
            try:
                fcntl.flock(lock_handle, fcntl.LOCK_EX | fcntl.LOCK_NB)
            except BlockingIOError:
                return False
        evict_dir = entry.parent / f".evict.{os.getpid()}.{uuid.uuid4().hex[:8]}"
        try:
            os.replace(entry, evict_dir)
        except OSError:
            return False
        shutil.rmtree(evict_dir, ignore_errors=True)
        if lock_handle is not None:
            lock_path.unlink(missing_ok=True)
        return True
    finally:
        if lock_handle is not None:
            lock_handle.close()


def enforce_cache_limit(
    root: str | os.PathLike | None = None,
    *,
    max_bytes: str | int | None = None,
    exclude=(),
) -> int:
    """Evict least-recently-used cache entries under `root` until size <= `max_bytes`."""
    limit = (
        parse_byte_size(max_bytes, None)
        if max_bytes is not None
        else cache_max_bytes()
    )
    if limit is None:
        return 0
    base = Path(root) if root is not None else cache_root()
    if not base.is_dir():
        return 0

    excluded = set()
    for p in exclude:
        path_obj = Path(p)
        excluded.add(path_obj)
        try:
            excluded.add(path_obj.resolve())
        except OSError:
            pass

    gc_lock_path = base / ".gc.lock"
    try:
        lock_file = gc_lock_path.open("a+")
    except OSError:
        return 0
    with lock_file:
        try:
            fcntl.flock(lock_file, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            return 0

        total_bytes = 0
        # A search may publish several candidates. Account for their bytes
        # without resolving and constructing every cache path on every put.
        # Resolve exclusions only when an entry could actually be evicted.
        candidates: list[tuple[int, str, int]] = []
        try:
            namespaces = list(base.iterdir())
        except OSError:
            return 0
        for ns_dir in namespaces:
            if ns_dir.name.startswith((".", "tmp.")) or ns_dir.is_symlink():
                continue
            try:
                with os.scandir(ns_dir) as children:
                    for child in children:
                        name = child.name
                        if name.startswith(".evict."):
                            shutil.rmtree(child.path, ignore_errors=True)
                            continue
                        if name.startswith((".", "tmp.")) or name.endswith(".lock"):
                            continue
                        try:
                            st = child.stat(follow_symlinks=False)
                            if not child.is_dir(follow_symlinks=False):
                                total_bytes += st.st_size
                                continue
                        except OSError:
                            continue
                        size = _tree_bytes(child.path)
                        if size > 0:
                            total_bytes += size
                            candidates.append((st.st_mtime_ns, child.path, size))
            except OSError:
                continue

        if total_bytes <= limit:
            return 0

        candidates.sort()
        evicted = 0
        for _, name, size in candidates:
            if total_bytes <= limit:
                break
            entry = Path(name)
            if excluded:
                try:
                    if entry in excluded or entry.resolve() in excluded:
                        continue
                except OSError:
                    continue
            if _evict_entry(entry, entry.with_name(entry.name + ".lock")):
                total_bytes -= size
                evicted += 1
        return evicted


def cache_key(payload) -> str:
    encoded = json.dumps(
        payload, sort_keys=True, separators=(",", ":"), default=str
    ).encode("utf-8")
    return hashlib.sha256(encoded).hexdigest()


class FileCacheManager:
    """Atomic file cache manager modeled after triton.runtime.cache.FileCacheManager."""

    def __init__(self, key: str, namespace: str = "artifacts"):
        self.key = key
        self.namespace = namespace
        self.cache_dir = os.path.join(str(cache_root()), namespace, key)
        os.makedirs(self.cache_dir, exist_ok=True)

    def _make_path(self, filename: str) -> str:
        return os.path.join(self.cache_dir, filename)

    def has_file(self, filename: str) -> bool:
        if always_compile():
            return False
        return os.path.exists(self._make_path(filename))

    def get_file(self, filename: str) -> str | None:
        if always_compile():
            return None
        path = self._make_path(filename)
        if os.path.exists(path):
            touch_cache_entry(self.cache_dir)
            return path
        return None

    def put(self, data: bytes | str, filename: str) -> str:
        binary = isinstance(data, bytes)
        if not binary:
            data = str(data)
        filepath = self._make_path(filename)
        rnd_id = str(uuid.uuid4())
        pid = os.getpid()
        temp_dir = os.path.join(self.cache_dir, f"tmp.pid_{pid}_{rnd_id}")
        os.makedirs(temp_dir, exist_ok=True)
        temp_path = os.path.join(temp_dir, filename)
        mode = "wb" if binary else "w"
        kw = {} if binary else {"encoding": "utf-8"}
        with open(temp_path, mode, **kw) as f:
            f.write(data)
        os.replace(temp_path, filepath)
        os.removedirs(temp_dir)
        touch_cache_entry(self.cache_dir)
        enforce_cache_limit(exclude=(self.cache_dir,))
        return filepath

    def get_json(self, filename: str):
        path = self.get_file(filename)
        if path is None:
            return None
        try:
            with open(path, "r", encoding="utf-8") as f:
                return json.load(f)
        except Exception:
            return None

    def put_json(self, obj, filename: str) -> str:
        text = json.dumps(obj, sort_keys=True)
        return self.put(text, filename)


def get_autotune(payload):
    key = cache_key(payload)
    mgr = FileCacheManager(key, namespace="autotune")
    record = mgr.get_json("winner.json")
    if not isinstance(record, dict) or "winner" not in record:
        return None
    raw_timings = record.get("timings") or {}
    timings = {}
    for k, v in raw_timings.items():
        try:
            ik = int(k)
        except (TypeError, ValueError):
            ik = k
        timings[ik] = list(v)
    return record["winner"], timings


def put_autotune(payload, winner, timings) -> str:
    key = cache_key(payload)
    mgr = FileCacheManager(key, namespace="autotune")
    serial_timings = {str(k): list(v) for k, v in (timings or {}).items()}
    return mgr.put_json({"winner": winner, "timings": serial_timings}, "winner.json")

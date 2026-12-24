"""Read a cache snapshot, or apply a previously confirmed snapshot on the SSH host."""

import hashlib
import json
import os
from pathlib import Path
import shutil
import stat
import sys
import uuid


def candidates(root, model):
    hub = root / "hf/hub"
    ms = root / "modelscope/models"
    if model.startswith("models--") and "/" not in model:
        return [hub / model]
    ms_only = model.startswith("modelscope/")
    parts = (model[len("modelscope/"):] if ms_only else model).split("/")
    if len(parts) != 2 or any(not part or part.startswith(".") for part in parts):
        raise SystemExit("invalid remote cache model")
    owner, repo = parts
    paths = [ms / owner / repo, ms / f"{owner}--{repo}"]
    if not ms_only:
        paths.append(hub / f"models--{owner}--{repo}")
    return paths


def inspect(path):
    # Never traverse links. A cache wrapper can point at another model's weights.
    info = path.lstat()
    snapshot.update(json.dumps([
        str(path), info.st_mode, info.st_dev, info.st_ino, info.st_size,
        info.st_mtime_ns, info.st_ctime_ns,
    ]).encode())
    if stat.S_ISDIR(info.st_mode):
        return sum(inspect(child) for child in sorted(path.iterdir()))
    if stat.S_ISREG(info.st_mode):
        key = (info.st_dev, info.st_ino)
        links[key] = links.get(key, 0) + 1
        return info.st_size if links[key] == info.st_nlink else 0
    if stat.S_ISLNK(info.st_mode):
        return 0
    raise SystemExit("unsupported file type in model cache")


def check_shared_links(directory, selected):
    # Another cached model may link to this directory or one of its weight files.
    for entry in os.scandir(directory):
        path = Path(entry.path)
        if path in selected:
            continue
        if entry.is_symlink():
            dst = path.resolve()
            if dst in selected or selected.intersection(dst.parents):
                raise SystemExit(f"model cache is still referenced by {path}")
        elif entry.is_dir():
            check_shared_links(path, selected)


req = json.load(sys.stdin)
root = Path(req["cache_dir"]).expanduser().resolve()
permanent = req["permanent"]
snapshot = hashlib.sha256(json.dumps([
    req["node"], req["host"], str(root), req["target"], permanent,
]).encode())
targets = []
links = {}
for path in candidates(root, req["target"]):
    if path.parent.resolve() != path.parent:
        raise SystemExit("model cache parent is a symlink")
    try:
        path.lstat()
    except FileNotFoundError:
        continue
    targets.append(dict(
        path=str(path), canonical_path=str(path.resolve()),
        is_symlink=path.is_symlink(), size_bytes=inspect(path),
    ))

if targets:
    selected = {Path(item["path"]) for item in targets}
    for directory in [root / "hf/hub", root / "modelscope/models"]:
        if directory.is_dir() and directory.resolve() == directory:
            check_shared_links(directory, selected)

digest = snapshot.hexdigest()
total = sum(item["size_bytes"] for item in targets)
if req["expected_snapshot"] is None:
    print(json.dumps(dict(
        cache_dir=str(root), targets=targets, snapshot=digest, total_bytes=total,
    )))
    sys.exit(0)
if req["expected_snapshot"] != digest:
    raise SystemExit("remote model cache changed since preview; regenerate delete-plan")

trash = None
if targets and not permanent:
    base = root / ".mira-trash"
    if base.is_symlink():
        raise SystemExit("refusing symlinked quarantine directory")
    trash = base / uuid.uuid4().hex
    trash.mkdir(parents=True)

deleted = []
for item in targets:
    path = Path(item["path"])
    if trash is not None:
        dest = trash / path.relative_to(root)
        dest.parent.mkdir(parents=True, exist_ok=True)
        path.rename(dest)
    elif item["is_symlink"] or not path.is_dir():
        path.unlink()
    else:
        shutil.rmtree(path)
    deleted.append(str(path))

print(json.dumps(dict(
    deleted_files=deleted, reclaimed_bytes=total, trash_dir=str(trash) if trash else None,
)))

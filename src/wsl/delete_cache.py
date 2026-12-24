"""Inspect the SSH model cache, enforce its LRU limit or apply a confirmed deletion."""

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


def walk(directory, skip=()):
    # scandir propagates unreadable directory errors, unlike Path.rglob.
    with os.scandir(directory) as entries:
        for entry in entries:
            path = Path(entry.path)
            if path in skip:
                continue
            info = entry.stat(follow_symlinks=False)
            yield path, info
            if stat.S_ISDIR(info.st_mode):
                yield from walk(path, skip)


def check_shared_links(symlinks, selected):
    for path, source in symlinks:
        # Protect both a referenced wrapper and its resolved weights.
        direct = Path(os.path.abspath(path.parent / os.readlink(path)))
        for dst in (direct, path.resolve()):
            for parent in (dst, *dst.parents):
                if parent in selected and selected[parent] != source:
                    raise SystemExit(f"model cache is still referenced by {path}")


def check_directory(path):
    if path.resolve() != path:
        raise SystemExit("model cache parent is a symlink")


def inspect_cache(root, max_gb, prune):
    entries = {}
    symlinks = []
    hardlinks = {}
    counted = set()
    hub = root / "hf/hub"
    ms = root / "modelscope/models"
    for base in (hub, ms):
        check_directory(base)
        try:
            base.stat()
        except FileNotFoundError:
            continue
        for path, info in walk(base):
            parts = path.relative_to(base).parts
            label = None
            mirror = False
            if base == hub and parts[0].startswith("models--"):
                label = parts[0]
                directory = hub / label
            elif base == ms and not parts[0].startswith("."):
                if "--" in parts[0]:
                    label = "modelscope/" + parts[0].replace("--", "/", 1)
                    directory = ms / parts[0]
                    mirror = True
                elif len(parts) >= 2 and not parts[1].startswith("."):
                    label = f"modelscope/{parts[0]}/{parts[1]}"
                    directory = ms / parts[0] / parts[1]

            if stat.S_ISLNK(info.st_mode):
                if prune:
                    if (label and path == directory) or (base == ms and len(parts) == 1):
                        raise SystemExit("refusing symlinked model cache directory")
                    symlinks.append((path, label))
                continue
            if not label:
                continue
            entry = entries.setdefault(label, dict(name=label, size_bytes=0, mtime=0, paths=[]))
            if path == directory:
                if not stat.S_ISDIR(info.st_mode):
                    continue
                entry["paths"].append((path, info))
                if not mirror:
                    entry["path"] = str(path)
                    entry["mtime"] = max(entry["mtime"], int(info.st_mtime))
            elif stat.S_ISREG(info.st_mode):
                key = (info.st_dev, info.st_ino)
                if prune and info.st_nlink > 1:
                    _, owners = hardlinks.setdefault(key, (info.st_nlink, []))
                    owners.append(label)
                # ModelScope's flat mirror is removed with its primary, not
                # charged separately against the configured LRU limit.
                if not mirror:
                    entry["mtime"] = max(entry["mtime"], int(info.st_mtime))
                    if key not in counted:
                        counted.add(key)
                        entry["size_bytes"] += info.st_size
            elif prune and not stat.S_ISDIR(info.st_mode):
                raise SystemExit("unsupported file type in model cache")

    ordered = sorted((e for e in entries.values() if "path" in e), key=lambda e: e["mtime"])
    total = sum(e["size_bytes"] for e in ordered)
    count = 0
    selected = {}
    if prune:
        for entry in ordered:
            if total <= max_gb * (1024**3):
                break
            for path, _ in entry["paths"]:
                selected[path] = entry["name"]
            total -= entry["size_bytes"]
            count += 1

    if selected:
        check_shared_links(symlinks, selected)
        removing = set(selected.values())
        for nlink, owners in hardlinks.values():
            if removing.intersection(owners) and (len(owners) != nlink or len(set(owners)) > 1):
                raise SystemExit("model cache contains shared hard links")
        for entry in ordered[:count]:
            for path, before in entry["paths"]:
                check_directory(path.parent)
                current = path.lstat()
                if not os.path.samestat(before, current) or before.st_ctime_ns != current.st_ctime_ns:
                    raise SystemExit("model cache changed during pruning")
                shutil.rmtree(path)

    remaining = sorted(ordered[count:], key=lambda e: e["size_bytes"], reverse=True)
    usage = shutil.disk_usage(root if root.exists() else Path.home())
    return dict(
        cache_dir=str(root), max_gb=max_gb, total_gb=round(total / (1024**3), 2),
        disk_free_gb=round(usage.free / (1024**3), 2),
        disk_total_gb=round(usage.total / (1024**3), 2),
        entries=[dict(name=e["name"], path=e["path"], size_bytes=e["size_bytes"],
                      size_mb=round(e["size_bytes"] / (1024**2), 1), mtime=e["mtime"])
                 for e in remaining],
        pruned=[e["name"] for e in ordered[:count]],
    )


req = json.load(sys.stdin)
root = Path(req["cache_dir"]).expanduser()
if req.get("prune") and root.is_symlink():
    raise SystemExit("refusing symlinked cache root")
root = root.resolve()
if "prune" in req:
    print(json.dumps(inspect_cache(root, req["max_gb"], req["prune"])))
    sys.exit(0)

permanent = req["permanent"]
snapshot = hashlib.sha256(json.dumps([
    req["node"], req["host"], str(root), req["target"], permanent,
]).encode())
targets = []
links = {}
for path in candidates(root, req["target"]):
    check_directory(path.parent)
    try:
        path.lstat()
    except FileNotFoundError:
        continue
    targets.append(dict(
        path=str(path), canonical_path=str(path.resolve()),
        is_symlink=path.is_symlink(), size_bytes=inspect(path),
    ))

if targets:
    selected = {Path(item["path"]): req["target"] for item in targets}
    for directory in [root / "hf/hub", root / "modelscope/models"]:
        if directory.is_dir() and directory.resolve() == directory:
            check_shared_links(((path, None) for path, info in walk(directory, selected)
                                if stat.S_ISLNK(info.st_mode)), selected)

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

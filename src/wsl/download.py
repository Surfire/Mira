"""Execute the confirmed Mira file selection on an SSH host via stdin."""

import hashlib
import json
import os
from pathlib import Path
import sys
import tempfile
import urllib.request


def direct_download(url, directory, file):
    name = file["rfilename"]
    if Path(name).name != name or name in ("", ".", ".."):
        raise ValueError("expected a single file name")
    directory.mkdir(parents=True, exist_ok=True)
    dest = directory / name
    # Do not truncate an existing model or publish an incomplete transfer.
    with tempfile.NamedTemporaryFile(dir=directory, suffix=".part") as tmp:
        digest = hashlib.sha256()
        with urllib.request.urlopen(url, timeout=60) as response:
            while block := response.read(1024 * 1024):
                tmp.write(block)
                digest.update(block)
        if file.get("size_bytes") is not None and tmp.tell() != file["size_bytes"]:
            raise ValueError("download size changed since preview")
        if file.get("sha256") and digest.hexdigest() != file["sha256"]:
            raise ValueError("download checksum changed since preview")
        tmp.flush()
        if dest.is_file() and not dest.is_symlink():
            with dest.open("rb") as existing:
                previous = hashlib.sha256()
                while block := existing.read(1024 * 1024):
                    previous.update(block)
            if previous.digest() == digest.digest():
                return dest
        os.link(tmp.name, dest)
    return dest


def download(req):
    root = Path(req["cache_dir"]).expanduser().resolve()
    files = req["files"]
    if not files:
        raise ValueError("empty file selection")
    if req["source"] == "url":
        (file,) = files
        directory = Path(req["target_dir"]).expanduser().resolve()
        if root not in directory.parents:
            raise ValueError("download directory is outside the model cache")
        return direct_download(req["repo"], directory, file)

    patterns = [f["rfilename"] for f in files]
    kwargs = {"revision": req["revision"], "allow_patterns": patterns}
    if req["source"] == "modelscope":
        os.environ["MODELSCOPE_CACHE"] = str(root / "modelscope")
        from modelscope import snapshot_download
        kwargs["cache_dir"] = os.environ["MODELSCOPE_CACHE"]
    elif req["source"] == "hf":
        os.environ["HF_HOME"] = str(root / "hf")
        os.environ["HF_ENDPOINT"] = req["hf_endpoint"]
        from huggingface_hub import snapshot_download
        kwargs["cache_dir"] = str(root / "hf/hub")
        if req["hf_endpoint"].rstrip("/") != "https://huggingface.co":
            kwargs["token"] = False
    else:
        raise ValueError("unknown download source")
    return snapshot_download(req["repo"], **kwargs)


if __name__ == "__main__":
    print("[mira-dl] ready ->", download(json.load(sys.stdin)), flush=True)

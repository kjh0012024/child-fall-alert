"""Fetch only the named members of a huge ZIP on a server (HTTP Range); zipfile checks every CRC.

  python scripts/zip_fetch.py URL BYTES OUT_DIR REGEX      # members whose FILE NAME fully matches REGEX
"""
import re, sys, zipfile
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from reextract_yolo import RemoteZip


def wanted(names, pattern):
    """members -> {flat file name: member}; refuses two members that would land on the same file."""
    got = {}
    for n in names:
        base = n.rsplit("/", 1)[-1]
        if re.fullmatch(pattern, base):
            assert base not in got and not base.startswith("."), f"unsafe or repeated name {base}"
            got[base] = n
    return got


def main(url, size, out, pattern):
    assert wanted(["a/b/x.mp4", "a/y.txt"], r"\w+\.mp4") == {"x.mp4": "a/b/x.mp4"}
    out = Path(out); out.mkdir(parents=True, exist_ok=True)
    size = int(size); remote = RemoteZip(url, size)
    from zip_index import directory_size
    cd = directory_size(remote.request(size - 70000, size)); remote.prefetch(size - cd - 70000, size)
    with zipfile.ZipFile(remote) as z:
        picked = wanted(z.namelist(), pattern)
        infos = sorted(((z.getinfo(m), b) for b, m in picked.items()), key=lambda x: x[0].header_offset)
        for info, base in infos:
            f = out / base
            if f.exists() and f.stat().st_size == info.file_size: continue
            end = min(size, info.header_offset + info.compress_size + 4096)
            remote.prefetch(info.header_offset, end)
            f.write_bytes(z.read(info)); print(f"{base} {f.stat().st_size / 1e6:.2f} MB", flush=True)
    print(f"{len(picked)} files in {out} | received {remote.received / 1e6:.1f} MB (directory included)")


if __name__ == "__main__":
    main(*sys.argv[1:5])

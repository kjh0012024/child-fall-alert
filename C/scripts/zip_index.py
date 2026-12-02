"""List what a huge ZIP on a server holds by reading only its directory (HTTP Range), never the files themselves.

  python scripts/zip_index.py URL BYTES OUT.csv [--limit-mb 20]
"""
import csv, struct, sys, zipfile
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from reextract_yolo import RemoteZip


def directory_size(tail):
    """Last bytes of a ZIP -> size of its central directory (ZIP64 record preferred when present)."""
    z64 = tail.rfind(b"PK\x06\x06")
    if z64 >= 0: return struct.unpack("<Q", tail[z64 + 40:z64 + 48])[0]
    end = tail.rfind(b"PK\x05\x06"); assert end >= 0, "no end-of-directory record in the tail"
    return struct.unpack("<I", tail[end + 12:end + 16])[0]


def main(url, size, out, limit_mb=20.0):
    import io
    b = io.BytesIO()
    with zipfile.ZipFile(b, "w") as z: z.writestr("a.txt", "x")
    assert directory_size(b.getvalue()) == 51                     # 46-byte header + 5-byte name
    size = int(size); remote = RemoteZip(url, size)
    cd = directory_size(remote.request(size - 70000, size))
    print(f"central directory {cd / 1e6:.2f} MB")
    assert cd <= limit_mb * 1e6, f"directory larger than the {limit_mb} MB agreed: not reading it"
    remote.prefetch(size - cd - 70000, size)
    with zipfile.ZipFile(remote) as z: items = z.infolist()
    with open(out, "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f); w.writerow(["name", "bytes", "compressed"])
        w.writerows((i.filename, i.file_size, i.compress_size) for i in items)
    print(f"{len(items)} entries -> {out} | received {remote.received / 1e6:.2f} MB in total")


if __name__ == "__main__":
    main(*sys.argv[1:4])

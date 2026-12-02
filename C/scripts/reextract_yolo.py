"""Re-extract Member A's UP-Fall training clips with YOLO26-Pose from the official RGB archives.

  python scripts/reextract_yolo.py --model yolo26n-pose.pt [--limit N | --only CLIP ...]

For every adult clip of upfall_A09_child that has per-frame camera timestamps, reads exactly those frames out of
the official Google Drive ZIP with HTTP Range requests (images stay in memory), runs YOLO26-Pose and writes
upfall_A09_yolo26/poses/<same clip_id>.npz with the same frame count and fps, so splits and fall times still apply.
Re-run to continue: finished clips are skipped. RemoteZip is taken from Member A's camera_window.py.

The person is the detection whose hips are nearest to the MediaPipe hips of that frame (or to the last chosen
ones); the MediaPipe coordinates are never copied. shortcut: this uses the old pose as a person selector, so it
does not measure tracking; use video_to_npz.py (ByteTrack) for that.
"""
import argparse, bisect, collections, csv, datetime as dt, io, json, re, time, urllib.request, zipfile
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import numpy as np
from PIL import Image

ROOT = Path(__file__).resolve().parent.parent
PACK, SRC, OUT = ROOT / "09_UPFall_MediaPipe_COCO17_classifier", ROOT / "upfall_A09_child", ROOT / "upfall_A09_yolo26"
STAMP = re.compile(r"(\d{4}-\d\d-\d\dT\d\d[_:]\d\d[_:]\d\d\.\d+)")
BLOCK, MAX_HIP_PX = 1024 * 256, 100


class RemoteZip(io.RawIOBase):
    """Seekable file over HTTP Range requests; refuses a server that answers with anything but that range."""
    def __init__(self, url, size):
        super().__init__()
        self.url, self.size, self.pos, self.span, self.received = url, size, 0, (0, b""), 0
        self.pages = collections.OrderedDict()

    def seekable(self): return True
    def tell(self): return self.pos

    def seek(self, offset, whence=0):
        self.pos = (0, self.pos, self.size)[whence] + offset
        if self.pos < 0: raise OSError("negative file offset")
        return self.pos

    def request(self, left, right):
        for attempt in range(3):
            try:
                req = urllib.request.Request(self.url, headers={"User-Agent": "UP-Fall educational pose processing",
                                             "Range": f"bytes={left}-{right - 1}", "Accept-Encoding": "identity"})
                with urllib.request.urlopen(req, timeout=40) as r:
                    if r.status != 206 or r.headers.get("Content-Range") != f"bytes {left}-{right - 1}/{self.size}":
                        raise ValueError(f"server did not supply the requested range (HTTP {r.status})")
                    data = r.read(right - left + 1)
                if len(data) != right - left: raise OSError("range length mismatch")
                self.received += len(data)
                return data
            except OSError:
                if attempt == 2: raise
                time.sleep(3 * (attempt + 1))

    def prefetch(self, left, right):
        self.span = left, self.request(left, right)

    def read(self, length=-1):
        stop = min(self.size, self.pos + length) if length >= 0 else self.size
        out = bytearray()
        while self.pos < stop:
            left, data = self.span
            if not left <= self.pos < left + len(data):
                left = (self.pos // BLOCK) * BLOCK
                if left not in self.pages:
                    self.pages[left] = self.request(left, min(self.size, left + BLOCK))
                    if len(self.pages) > 12: self.pages.popitem(last=False)
                data = self.pages[left]
            end = min(stop, left + len(data))
            out.extend(data[self.pos - left:end - left]); self.pos = end
        return bytes(out)


def stamp(text):
    return dt.datetime.fromisoformat(STAMP.search(text)[1].replace("_", ":"))


def fetch(job):
    """-> (list of PNG bytes in frame order, bytes received)"""
    clip, meta, wanted = job
    url = "https://drive.usercontent.google.com/download?id=" + meta["file_id"] + "&export=download&confirm=t"
    handle = RemoteZip(url, int(meta["bytes"]))
    with handle, zipfile.ZipFile(handle) as z:
        entries = {stamp(Path(i.filename).name): i for i in z.infolist()
                   if i.filename.lower().endswith(".png") and "__MACOSX" not in i.filename and not Path(i.filename).name.startswith(".")}
        lost = [t for t in wanted if t not in entries]
        if lost: raise LookupError(f"{len(lost)}/{len(wanted)} frame timestamps are not in {meta['name']}")
        bounds = sorted(i.header_offset for i in z.infolist()) + [z.start_dir]
        order = sorted({entries[t].filename: entries[t] for t in wanted}.values(), key=lambda i: i.header_offset)
        blobs, i = {}, 0
        while i < len(order):                                   # neighbouring frames share one request (<= 8 MB)
            left, j = order[i].header_offset, i
            right = bounds[bisect.bisect_right(bounds, left)]
            while j + 1 < len(order):
                start = order[j + 1].header_offset
                end = bounds[bisect.bisect_right(bounds, start)]
                if start - right > 100_000 or end - left > 8 * 1024 * 1024: break
                j, right = j + 1, end
            handle.prefetch(left, right)
            for e in order[i:j + 1]: blobs[e.filename] = z.read(e)     # ZipFile checks the CRC
            i = j + 1
    return [blobs[entries[t].filename] for t in wanted], handle.received


def pose(model, blobs, ref):
    """ref: MediaPipe (T,17,3) of the same frames. -> YOLO (T,17,3), per-frame chosen flag, hip distances."""
    images = [Image.open(io.BytesIO(b)).convert("RGB") for b in blobs]
    assert all(im.size == (640, 480) for im in images), f"unexpected image size {images[0].size}"
    out = np.zeros((len(images), 17, 3), np.float32); found = np.zeros(len(images), bool); dist = []; last = None
    for start in range(0, len(images), 16):
        for i, r in enumerate(model.predict(images[start:start + 16], imgsz=640, conf=0.18, device="cpu", verbose=False), start):
            has_ref = (ref[i, [11, 12], 2] > 0).all()
            target = ref[i, 11:13, :2].mean(0) if has_ref else last
            if r.boxes is None or not len(r.boxes): continue
            k = r.keypoints.data.cpu().numpy()
            if target is None:
                pick = int(r.boxes.conf.argmax())
            else:
                d = np.linalg.norm(k[:, 11:13, :2].mean(1) - target, axis=1); pick = int(d.argmin())
                if d[pick] > MAX_HIP_PX: continue
                if has_ref: dist.append(float(d[pick]))
            out[i], found[i], last = k[pick], True, k[pick, 11:13, :2].mean(0)
    return out, found, dist


def jobs():
    arch = {r["name"]: r for r in csv.DictReader(open(PACK / "reprocess_official_rgb/official_archives.csv", encoding="utf-8-sig"))}
    prov = json.load(open(PACK / "provenance.json"))
    rows = [r for r in csv.DictReader(open(SRC / "labels.csv", encoding="utf-8-sig")) if r["age"] == "adult"]
    todo, skipped = [], []
    for r in rows:
        m = prov[r["clip_id"]]
        name = f"Subject{m['subject']}Activity{m['activity']}Trial{m['trial']}Camera{m['camera']}.zip"
        times = [f["camera_timestamp"] for f in csv.DictReader(open(PACK / "frames" / f"{r['clip_id']}.csv", encoding="utf-8-sig"))]
        if not all(times) or name not in arch: skipped.append(r["clip_id"]); continue
        todo.append((r, (r["clip_id"], arch[name], [stamp(t) for t in times])))
    return todo, skipped


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--model", required=True); p.add_argument("--limit", type=int); p.add_argument("--only", nargs="*")
    a = p.parse_args()
    from ultralytics import YOLO
    model = YOLO(a.model)
    todo, skipped = jobs()
    (OUT / "poses").mkdir(parents=True, exist_ok=True); (OUT / "qc").mkdir(exist_ok=True)
    pending = [x for x in todo if not (OUT / "poses" / f"{x[1][0]}.npz").exists() and (not a.only or x[1][0] in a.only)][:a.limit]
    print(f"{len(todo)} clips usable, {len(skipped)} without timestamps/archive, {len(pending)} to do now", flush=True)
    total, fails, t0 = 0, 0, time.time()
    with ThreadPoolExecutor(2) as pool:
        queue = collections.deque()
        it = iter(pending)
        def fill():
            while len(queue) < 3:
                x = next(it, None)
                if x is None: return
                queue.append((x, pool.submit(fetch, x[1])))
        fill()
        n = 0
        while queue:
            (row, job), future = queue.popleft()
            clip = job[0]; n += 1
            try:
                blobs, received = future.result()
                src = np.load(SRC / "poses" / f"{clip}.npz", allow_pickle=False)
                kp, found, dist = pose(model, blobs, src["keypoints"])
                assert len(kp) == len(src["keypoints"])
                tmp = OUT / "poses" / f"{clip}.tmp.npz"
                np.savez_compressed(tmp, keypoints=kp, fps=src["fps"], img_shape=np.array([480, 640], np.int32), track_id=np.where(found, 1, -1))
                qc = {"found": float(found.mean()), "hip_px_median": float(np.median(dist)) if dist else None, "MB": received / 1e6}
                (OUT / "qc" / f"{clip}.json").write_text(json.dumps(qc))
                tmp.replace(OUT / "poses" / f"{clip}.npz")
                total += received; fails = 0
                print(f"[{n}/{len(pending)}] {clip} found {qc['found']:.2f} hip {qc['hip_px_median']} px, {qc['MB']:.0f} MB, "
                      f"total {total / 1e9:.2f} GB, {(time.time() - t0) / n:.0f} s/clip", flush=True)
            except Exception as e:                                     # keep going; stop if the source is refusing us
                fails += 1
                print(f"[{n}/{len(pending)}] {clip} FAILED {type(e).__name__}: {e}", flush=True)
                if fails >= 5:
                    for _, f in queue: f.cancel()
                    raise SystemExit("5 failures in a row (Drive limit or network?). Re-run later to continue.")
            fill()
    done = [r for r, j in todo if (OUT / "poses" / f"{j[0]}.npz").exists()]
    with open(OUT / "labels.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(todo[0][0])); w.writeheader()
        w.writerows([{**r, "source": "upfall_rgb_yolo26n"} for r in done])
    print(f"finished: {len(done)}/{len(todo)} clips in {OUT}")


if __name__ == "__main__":
    main()

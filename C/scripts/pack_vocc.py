"""Waits for train_mix_vocc, then writes vocc_bundle.zip (everything a GPU machine needs for run_lstc_gpu.py --vocc)."""
import time, zipfile
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
done = ROOT / "train_mix_vocc/fall_times_child.csv"      # written last by add_video_occ.py
while not done.exists(): time.sleep(60)
time.sleep(30)
out = ROOT / "vocc_bundle.zip"
with zipfile.ZipFile(ROOT / "gpu_bundle.zip") as old, zipfile.ZipFile(out, "w", zipfile.ZIP_DEFLATED) as z:
    for n in old.namelist():
        if not n.startswith(("cv_gpu/train_mix_child/", "cv_gpu/scripts/")): z.writestr(n, old.read(n))
    for f in [ROOT / "scripts" / s for s in ("train_cls.py", "skel.py", "models.py", "run_lstc_gpu.py")] + \
             sorted(f for f in (ROOT / "train_mix_vocc").rglob("*") if f.is_file()):
        z.write(f, "cv_gpu/" + f.relative_to(ROOT).as_posix())
    assert "cv_gpu/train_mix_vocc/labels.csv" in z.namelist()
print(out, f"{out.stat().st_size / 1e6:.0f} MB", time.strftime("%H:%M"))

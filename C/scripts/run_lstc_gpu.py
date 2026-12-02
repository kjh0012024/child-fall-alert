"""The 9 LSTC runs on any machine with an NVIDIA GPU (Windows or Linux). Run from the unpacked bundle:

  python scripts/run_lstc_gpu.py

Safe to re-run after a stop: finished runs are skipped, a partial one continues from its last epoch.
Writes runs_final/lstc_<condition>_s<seed>/ and, at the end, lstc_results.zip (send that back).
--vocc instead runs the 6 video-occlusion runs on train_mix_vocc -> lstc_vocc_results.zip.
--hard instead runs the 3 hard-negative runs on train_mix_hard -> lstc_hard_results.zip.
--improve instead runs 9 runs on train_mix_vocc (body trajectory kept / coarse fall labels dropped / both)
-> lstc_improve_results.zip.
--ha instead runs the 3 high-angle runs on train_mix_ha -> lstc_ha_results.zip.
Quick path check without a GPU: python scripts/run_lstc_gpu.py --model tcn --epochs 1 --device cpu --out runs_smoke
"""
import argparse, os, subprocess, sys, time, zipfile
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
CLIPS = {"upfall_A09_yolo26": 428, "train_mix_child": 1845}


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--model", default="lstc"); p.add_argument("--epochs", type=int, default=30)
    p.add_argument("--device", default="cuda"); p.add_argument("--out", default="runs_final")
    p.add_argument("--vocc", action="store_true"); p.add_argument("--hard", action="store_true"); p.add_argument("--improve", action="store_true")
    p.add_argument("--ha", action="store_true")
    a = p.parse_args()
    import numpy, timm, torch                                   # fail now, not after the first run starts
    if a.device == "cuda":
        assert torch.cuda.is_available(), "PyTorch sees no CUDA GPU: install the CUDA build from pytorch.org"
        print("GPU:", torch.cuda.get_device_name(0))
    conds = (("adult_occ", "upfall_A09_yolo26", 0.5), ("mix", "train_mix_child", 0), ("mix_occ", "train_mix_child", 0.5))
    clips = CLIPS
    if a.vocc or a.hard or a.ha:
        data = "train_mix_ha" if a.ha else "train_mix_hard" if a.hard else "train_mix_vocc"
        conds = (("ha_occ", data, 0.5),) if a.ha else (("hard_occ", data, 0.5),) if a.hard else (("vocc", data, 0), ("vocc_occ", data, 0.5))
        rows = (ROOT / data / "labels.csv").read_text(encoding="utf-8-sig").strip().splitlines()
        clips = {data: len(rows) - 1}
    extra = {}
    if a.improve:
        data = "train_mix_vocc"
        extra = {"win_occ": ["--center", "window"], "clean_occ": ["--drop-coarse", "0.9"],
                 "winclean_occ": ["--center", "window", "--drop-coarse", "0.9"]}
        conds = tuple((c, data, 0.5) for c in extra)
        rows = (ROOT / data / "labels.csv").read_text(encoding="utf-8-sig").strip().splitlines()
        clips = {data: len(rows) - 1}
    outs = []
    for d, n in clips.items():
        got = len(list((ROOT / d / "poses").glob("*.npz")))
        assert got == n, f"{d}: {got} pose files, expected {n} (unpack the whole bundle again)"
    assert len(list((ROOT / "data/A_02/evidence").glob("*phase_QC.csv"))), "data/A_02/evidence is missing"
    env = {**os.environ, "LSTC_MDA_DIR": str(ROOT / "LSTC-MDA"), "PYTHONUTF8": "1"}
    for s in range(3):
        for cond, data, occ in conds:
            out = f"{a.out}/{a.model}_{cond}_s{s}"; outs.append(ROOT / out)
            if (ROOT / out / "ext_preds.csv").exists() and not (ROOT / out / "last.pt").exists():
                print("skip", out); continue
            falls = ["data/fall_times_a09.csv", "data/A_02/evidence/*phase_QC.csv"]
            if data.startswith("train_mix"): falls.append(f"{data}/fall_times_child.csv")
            print("start", out, time.strftime("%H:%M"), flush=True)
            subprocess.run([sys.executable, "-u", "-W", "ignore", "scripts/train_cls.py", data, "--model", a.model, "--lr", "3e-4",
                            "--binary", "--win", "3", "--stride", "0.5", "--epochs", str(a.epochs), "--bs", "64", "--seed", str(s),
                            "--occ", str(occ), "--out", out, "--device", a.device, *extra.get(cond, []), "--ext", "data/A_02", "--falls", *falls],
                           cwd=ROOT, env=env, check=True)
    keep = [f for d in outs for f in d.glob("*") if f.name in ("best.pt", "args.json") or f.suffix == ".csv"]
    assert sum(f.name == "best.pt" for f in keep) == len(outs)
    result = ROOT / f"{a.model}_{'ha_' if a.ha else 'improve_' if a.improve else 'hard_' if a.hard else 'vocc_' if a.vocc else ''}results.zip"
    with zipfile.ZipFile(result, "w", zipfile.ZIP_DEFLATED) as z:
        for f in sorted(keep): z.write(f, f.relative_to(ROOT).as_posix())
    print(f"all {len(outs)} done ->", result)


if __name__ == "__main__":
    main()

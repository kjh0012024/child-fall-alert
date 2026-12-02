"""Does treating low-confidence YOLO joints as "not seen" cut false alarms under occlusion? No training.

  python scripts/conf_gate.py runs_final/conf_gate.md

Variants: raw (as now); mask@t = joints with conf < t become missing; fill@t = the same, then interpolated
(skel.fill_missing). Fixed before looking at results: variant and alarm threshold are chosen per model by the mean
window macro-F1 of THREE VALIDATION sets (clean adult+child, child with legs hidden, child with a strip hidden).
Test sets are only reported, for raw and for the chosen setting.
"""
import sys
from pathlib import Path
import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "scripts"))
from eval_all import THRESHOLDS, join, score, windows
from skel import fill_missing, read_falls

VARIANTS = [("raw", 0, False)] + [(f"{'fill' if f else 'mask'}@{t}", t, f) for f in (False, True) for t in (0.05, 0.2, 0.5)]


def gate(tau, fill):
    def change(_, kp):
        k = np.array(kp, np.float32); k[k[..., 2] < tau] = 0
        return fill_missing(k) if fill else k
    return change


def self_check():
    k = np.ones((3, 17, 3), np.float32); k[1, 0] = (9, 9, 0.1)
    assert not gate(0.2, False)(None, k)[1, 0].any() and (gate(0.05, False)(None, k) == k).all()
    assert tuple(gate(0.2, True)(None, k)[1, 0, :2]) == (1, 1) and tuple(k[1, 0, :2]) == (9, 9)


def main():
    out = ROOT / sys.argv[1]; self_check()
    import csv, torch
    from train_cls import load, run_eval
    read = lambda f: list(csv.DictReader(open(f, encoding="utf-8-sig")))
    child, adult, mix = ROOT / "ofsyn_child_yolo26s", ROOT / "upfall_A09_yolo26", ROOT / "train_mix_child"
    falls = read_falls([ROOT / "data/fall_times_a09.csv", *sorted((ROOT / "data/A_02/evidence").glob("*phase_QC.csv")), child / "fall_times.csv"])
    child_val = {r["clip_id"] for r in read(mix / "labels.csv") if r.get("age") == "child"}
    seen = {r["subject"] for r in read(adult / "labels.csv") if r["split"] == "train"}
    ext = {r["clip_id"] for r in read(ROOT / "data/A_02/labels.csv") if r["subject"] not in seen}
    real = ROOT / "kinder_real_openpose_all"
    bc = {r["clip_id"] for r in read(real / "labels.csv") if r["age_group"] in ("B", "C")}
    val = {"val clean": lambda ch: join([windows(adult, "val", falls, change=ch), windows(mix, "val", falls, keep=child_val, change=ch)]),
           "val child legs hidden": lambda ch: windows(ROOT / "ofsyn_child_occ_lower_val", "val", falls, change=ch),
           "val child strip hidden": lambda ch: windows(ROOT / "ofsyn_child_occ_pillar_val", "val", falls, change=ch)}
    test = {"adult test": lambda ch: windows(adult, "test", falls, change=ch),
            "external": lambda ch: windows(ROOT / "data/A_02", None, falls, keep=ext, change=ch),
            "child synthetic test": lambda ch: windows(child, "test", falls, change=ch),
            "child test, legs hidden": lambda ch: windows(ROOT / "ofsyn_child_occ_lower", None, falls, change=ch),
            "child test, strip hidden": lambda ch: windows(ROOT / "ofsyn_child_occ_pillar", None, falls, change=ch),
            "real children 36-71 mo (OpenPose)": lambda ch: windows(real, None, falls, keep=bc, change=ch or gate(0, True))}
    runs = lambda d, p: [d / f"{p}_s{s}/best.pt" for s in range(3)]
    files = {"ShiftGCN mix+occ": runs(ROOT / "runs_final/local", "mix_occ_shiftgcn"), "TCN mix+occ": runs(ROOT / "runs_final/local", "mix_occ_tcn"),
             "ShiftGCN adult, no occlusion training (control)": runs(ROOT / "runs_yolo26", "yolo_shiftgcn"),
             "current lstc_yolo_s0": [ROOT / "runs_yolo26/lstc_yolo_s0/best.pt"]}
    models = {n: [load(f) for f in fs] for n, fs in files.items()}

    def probs(net_list, X, y):
        Xt, yt = torch.from_numpy(X), torch.from_numpy(y.astype(np.int64))
        return [np.asarray(run_eval(net, Xt, yt, "cpu")[1])[:, 1] for net in net_list]

    md = ["# Low-confidence joints treated as missing (no retraining). Mean over runs.", "", __doc__.split("Variants:")[1].strip()]
    data = {(s, v): make(gate(t, f) if t else None) for s, make in val.items() for v, t, f in VARIANTS}
    for name, nets in models.items():
        table = {}
        for v, _, _ in VARIANTS:
            ps = {s: probs(nets, data[s, v][0], data[s, v][1]) for s in val}
            for thr in THRESHOLDS:
                table[v, thr] = [float(np.mean([score(data[s, v][1], p, data[s, v][2], thr)[4] for p in ps[s]])) for s in val]
        best = max(table, key=lambda k: np.mean(table[k]))
        md += ["", f"## {name}", "", "Validation macro-F1 (chosen row in bold):", "", "| variant | alarm threshold | " + " | ".join(val) + " | mean |", "|" + "---|" * 6]
        for k, f1 in table.items():
            row = f"| {k[0]} | {k[1]} | " + " | ".join(f"{x:.3f}" for x in f1) + f" | {np.mean(f1):.3f} |"
            md.append(row.replace(f"| {k[0]} |", f"| **{k[0]}** |") if k == best else row)
        md += ["", f"Test (chosen: {best[0]}, threshold {best[1]}):", "", "| set | setting | falls caught | normal alarmed | macro-F1 |", "|" + "---|" * 5]
        shown = dict.fromkeys([("raw", 0.5), ("raw", best[1]), best])
        cache = {}
        for s, make in test.items():
            for v, thr in shown:
                if (s, v) not in cache:
                    t, f = next((t, f) for n, t, f in VARIANTS if n == v)
                    X, y, clip, _ = make(gate(t, f) if t else None)
                    cache[s, v] = (y, clip, probs(nets, X, y))
                y, clip, ps = cache[s, v]
                r = np.array([score(y, p, clip, thr) for p in ps], float).mean(0)
                fell = f"{r[0]:.1f}/{r[1]:.0f}" if r[1] else "-"
                md.append(f"| {s} | {v} @ {thr} | {fell} | {r[2]:.1f}/{r[3]:.0f} ({r[2] / max(r[3], 1):.1%}) | {r[4]:.3f} |")
            out.write_text("\n".join(md) + "\n"); print("done", name, s, flush=True)


if __name__ == "__main__":
    main()

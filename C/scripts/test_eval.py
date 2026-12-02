"""THE test evaluation, settings frozen in runs_final/criteria.md before it was run. Needs only the test_bundle.

  python scripts/test_eval.py                      # on the GPU machine, from cv_gpu/ -> test_results.md, test_results.zip
  python scripts/test_eval.py --smoke              # path check on a few windows; its numbers mean nothing

Primary: vocc_occ 3-run average OR the rule, threshold 0.2. Also reported (not used to choose): the same average
at 0.7 without the rule (second alarm level), run s2 alone + rule, win_occ average + rule, the previous model at 0.5,
the rule alone. Counts are per clip: falls caught / normal clips alarmed.
"""
import argparse, hashlib, json, os, sys, zipfile
from pathlib import Path
import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "scripts"))
os.environ.setdefault("LSTC_MDA_DIR", str(ROOT / "LSTC-MDA"))
from eval_all import conditions, score
from final_pick import CHILD, REAL, checks

VOCC = [f"runs_vocc/lstc_vocc_occ_s{s}/best.pt" for s in range(3)]
WIN = [f"runs_improve/lstc_win_occ_s{s}/best.pt" for s in range(3)]
OLD = "runs_yolo26/lstc_yolo_s0/best.pt"
SHA = {VOCC[0]: "b954219886b4992c", VOCC[1]: "50fc21c4f2ba43e7", VOCC[2]: "3802f0ef4f0f0717"}   # the deployed weights
#          name, weights, rule OR-ed, threshold
SETTINGS = [("PRIMARY vocc_occ x3 + rule @0.2", VOCC, True, 0.2), ("vocc_occ x3 @0.7 (second level)", VOCC, False, 0.7),
            ("vocc_occ s2 + rule @0.2", VOCC[2:], True, 0.2), ("win_occ x3 + rule @0.2", WIN, True, 0.2),
            ("previous lstc_yolo_s0 @0.5", [OLD], False, 0.5), ("rule only", [], True, 0.5)]


def combine(probs, rule, use_rule):
    """probs: list of per-window fall probabilities (may be empty); a firing rule forces the alarm."""
    p = np.mean(probs, 0) if probs else np.zeros(len(rule))
    return np.where(rule, 1.0, p) if use_rule else p


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--smoke", action="store_true"); ap.add_argument("--device", default="cuda")
    a = ap.parse_args()
    assert combine([np.array([.1, .3]), np.array([.3, .5])], np.array([False, True]), True).tolist() == [0.2, 1.0]
    assert combine([], np.array([False, True]), True).tolist() == [0.0, 1.0]
    import torch
    from rule_baseline import classify_window
    from train_cls import load, run_eval
    if a.device == "cuda": assert torch.cuda.is_available(), "PyTorch sees no CUDA GPU"; print("GPU:", torch.cuda.get_device_name(0))
    files = sorted({f for _, w, _, _ in SETTINGS for f in w})
    for f, want in SHA.items():
        got = hashlib.sha256((ROOT / f).read_bytes()).hexdigest()[:16]
        assert got == want, f"{f} is not the deployed weight ({got} != {want})"
    nets = {f: load(ROOT / f).to(a.device) for f in files}
    th = json.load(open(ROOT / "runs_yolo26/rule/args.json"))
    out = ROOT / ("test_smoke" if a.smoke else "test_results"); out.mkdir(exist_ok=True)
    md = ["# Test evaluation (frozen settings)" + (" — SMOKE RUN, numbers meaningless" if a.smoke else ""), "",
          "falls caught / normal clips alarmed (per clip), window macro-F1."]
    res, saved = {}, {}
    todo = conditions(["adult test", "external", "child synthetic test", "real children 36-71", "real children 20-35"])
    assert len(todo) == 9, list(todo)
    for name, make in todo.items():
        X, y, clip, feat = make()
        if a.smoke: X, y, clip, feat = X[:64], y[:64], clip[:64], feat[:64]
        rule = classify_window(feat, th["t_tilt"], th["t_drop"], th["both"])[:, 1] > 0.5
        center = {f: n.center for f, n in nets.items()}
        assert center and all(center[f] == "frame" for f in VOCC + [OLD])
        Xw = None
        if any(c == "window" for c in center.values()):           # same windows, built the way those models were trained
            import eval_all
            eval_all.CENTER = "window"; Xw, y2, clip2, _ = make(); eval_all.CENTER = "frame"
            if a.smoke: Xw, y2, clip2 = Xw[:64], y2[:64], clip2[:64]
            assert (y2 == y).all() and clip2 == clip
        yt = torch.from_numpy(y.astype(np.int64))
        p = {f: np.asarray(run_eval(n, torch.from_numpy(Xw if n.center == "window" else X), yt, a.device)[1])[:, 1] for f, n in nets.items()}
        md += ["", f"## {name}: {len(y)} windows, {len(set(clip))} clips", "", "| setting | falls caught | normal alarmed | macro-F1 |", "|---|---|---|---|"]
        for label, weights, use_rule, thr in SETTINGS:
            q = combine([p[f] for f in weights], rule, use_rule); r = score(y, q, clip, thr); res[label, name] = r
            md.append(f"| {label} | " + (f"{r[0]}/{r[1]}" if r[1] else "-") + f" | " + (f"{r[2]}/{r[3]} ({r[2] / r[3]:.1%})" if r[3] else "-") + f" | {r[4]:.3f} |")
        saved[name] = {**p, "rule": rule, "label": y, "clip": np.array(clip)}
        (out / "results.md").write_text("\n".join(md) + "\n"); print("done", name, flush=True)
    for name, v in saved.items(): np.savez_compressed(out / (name.replace(" ", "_").replace(",", "") + ".npz"), **v)
    needed = ("adult test", "external", REAL) + CHILD
    rr = res["rule only", REAL]
    md += ["", "## Adoption conditions of criteria.md (written for threshold choice by F1; reported as they are)", "",
           "| setting | condition | result | value |", "|---|---|---|---|"]
    for label in (SETTINGS[0][0], SETTINGS[2][0], SETTINGS[3][0]):
        cur = {c: res[SETTINGS[4][0], c] for c in needed}
        md += [f"| {label} | {n} | {'pass' if ok else 'FAIL'} | {v} |"
               for n, ok, v in checks({c: res[label, c] for c in needed}, cur, rr[2] / max(rr[3], 1))]
    (out / "results.md").write_text("\n".join(md) + "\n")
    with zipfile.ZipFile(ROOT / (out.name + ".zip"), "w", zipfile.ZIP_DEFLATED) as z:
        for f in sorted(out.glob("*")): z.write(f, f"{out.name}/{f.name}")
    print(("smoke run done" if a.smoke else "\n".join(md) + "\n\nTEST DONE") + f" -> {ROOT / (out.name + '.zip')}")


if __name__ == "__main__":
    main()

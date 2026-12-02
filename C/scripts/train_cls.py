"""Train / evaluate the skeleton classifier (3-class, or normal/fall with --binary) on Member B's pose pack.

  python scripts/train_cls.py DATA --model lstc     --out runs/lstc_adult_child
  python scripts/train_cls.py DATA --model lstc     --out runs/lstc_adult --no-child
  python scripts/train_cls.py DATA --model shiftgcn --out runs/shift_adult_child
  python scripts/train_cls.py DATA --win 3 --falls "DATA/evidence/*phase_QC.csv" --ext OTHER_DATA   # 3s windows
  python scripts/train_cls.py upfall_A09_child --binary --win 3 --falls data/fall_times_a09.csv --out runs/x

Writes to --out: best.pt, log.csv (learning curve), val_preds.csv / test_preds.csv (per-clip probs,
val is what Member D tunes thresholds on), args.json (hyper-parameters).
Inference (Member D), once per frame or every few frames, per track ID:
  model = load("runs/x/best.pt")
  probs = predict(model, keypoints, fps)   # keypoints = last model.win_sec seconds of that ID, (T,17,3) raw pixels
"""
import argparse, csv, glob, json, sys
from pathlib import Path
import numpy as np
import torch
import torch.nn as nn

sys.path.insert(0, str(Path(__file__).parent))  # so sibling modules import under `python -I` too
from skel import BINARY, CLASSES, coarse_fall, load_split, load_windows, read_falls, to_input, window_frames
from models import build_model


def load(path):
    ck = torch.load(path, map_location="cpu")
    assert ck["classes"] in (CLASSES, BINARY), f"unknown checkpoint classes {ck['classes']}"
    model = build_model(ck["model"], len(ck["classes"]))
    model.load_state_dict(ck["state"])
    model.T, model.win_sec, model.classes = ck["T"], ck["win_sec"], ck["classes"]
    model.center = ck.get("center", "frame")
    return model.eval()


@torch.no_grad()
def predict(model, keypoints, fps):
    """keypoints (T,17,3) raw pixel x,y,conf of ONE person, spanning model.win_sec seconds at any fps
    -> probs in model.classes order. Model must be on CPU."""
    sec = len(keypoints) / fps
    if not 0.75 * model.win_sec <= sec <= 1.25 * model.win_sec:
        raise ValueError(f"window spans {sec:.1f}s but the model was trained on {model.win_sec:.1f}s clips: "
                         f"pass the last {model.win_sec:.1f}s of frames (wait until the track is that long)")
    x = torch.from_numpy(to_input(np.asarray(keypoints, np.float32), model.T, model.center))[None]
    return model(x).softmax(1)[0].numpy()


def metrics(y, probs):
    n = probs.shape[1]
    cm = np.zeros((n, n), int)  # rows = truth, cols = prediction
    np.add.at(cm, (y, probs.argmax(1)), 1)
    tp = np.diag(cm)
    f1 = np.where(cm.sum(0) + cm.sum(1) > 0, 2 * tp / np.maximum(cm.sum(0) + cm.sum(1), 1), np.nan)  # class absent everywhere -> nan, not 0
    return cm, f1, tp[-1] / cm[-1].sum() if cm[-1].sum() else np.nan   # recall of the most severe class


@torch.no_grad()
def run_eval(model, X, y, dev):
    model.eval()
    logits = torch.cat([model(X[i:i + 256].to(dev)).cpu() for i in range(0, len(X), 256)])
    return nn.functional.cross_entropy(logits, y).item(), logits.softmax(1).numpy()


def show(name, y, probs, classes):
    cm, f1, rec = metrics(y, probs)
    print(f"\n[{name}] n={len(y)}  macro-F1={np.nanmean(f1):.3f}  {classes[-1]} recall={rec:.3f}")
    print("  F1 per class:", dict(zip(classes, f1.round(3).tolist())))
    print("  confusion (rows=truth, cols=pred):\n" + "\n".join(f"  {c:15}{row}" for c, row in zip(classes, cm)))


def save_preds(path, rows, probs, classes):
    with open(path, "w", newline="") as f:
        w = csv.writer(f); w.writerow(["clip_id", "label", "age"] + [f"p_{c}" for c in classes])
        for r, pr in zip(rows, probs): w.writerow([r["clip_id"], r["label"], r["age"]] + [f"{v:.5f}" for v in pr])


def save(obj, path):   # a power cut mid-write must not leave a broken checkpoint
    tmp = path.with_suffix(".tmp"); torch.save(obj, tmp); tmp.replace(path)


def drop_joints(x, p):
    """Occlusion augmentation on (N,3,T,V,M): hide random joints for random time spans, as a real detector does.
    Each sample draws its own rate in [0, 2p]; a hidden joint-frame has x, y and conf all 0. About p/2 of all
    joint-frames end up hidden on average, plus a short whole-body gap in a fraction p of the samples."""
    if p <= 0: return x
    N, _, T, V, M = x.shape
    t = torch.arange(T, device=x.device)[None, :, None]
    def span(n, longest):                                   # (N,T,n) True inside one random span per column
        length = (torch.rand(N, 1, n, device=x.device) * longest).long() + 1
        start = (torch.rand(N, 1, n, device=x.device) * (T - length + 1)).long()
        return (t >= start) & (t < start + length)
    rate = torch.rand(N, 1, 1, device=x.device) * 2 * p
    hide = span(V, T) & (torch.rand(N, 1, V, device=x.device) < rate)
    # shortcut: every joint is equally likely to be hidden; weight wrists/ankles if real miss rates are measured
    hide |= span(1, T // 8) & (torch.rand(N, 1, 1, device=x.device) < p)
    return x * (~hide)[:, None, :, :, None]


SWAP = [0, 2, 1, 4, 3, 6, 5, 8, 7, 10, 9, 12, 11, 14, 13, 16, 15]                    # COCO left <-> right
PARTS = ([13, 14, 15, 16], [11, 12, 13, 14, 15, 16], [1, 3, 5, 7, 9, 11, 13, 15], [2, 4, 6, 8, 10, 12, 14, 16],
         [0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10], [5, 7, 9], [6, 8, 10], [11, 13, 15], [12, 14, 16])   # connected body parts


def augment(x, p):
    """Occlusion-robust augmentation on (N,3,T,V,M), hip-centred torso units. Off when p <= 0.
    Always: left-right mirror (half of the samples), body size 0.85-1.15, joint jitter 0.03.
    With probability p: one connected body part is hidden for a contiguous 25-100 % of the frames, either
    MISSING (x, y, conf = 0, an undetected joint) or WRONG (large noise, still "seen", what YOLO does when occluded).
    With probability p/2: everyone vanishes for 5-25 % of the frames."""
    if p <= 0: return x
    x = x.clone(); N, _, T, V, _ = x.shape; dev = x.device
    flip = torch.rand(N, device=dev) < 0.5
    m = x[flip][:, :, :, SWAP]; m[:, 0] *= -1; x[flip] = m
    seen = x[:, 2:3] > 0
    xy = x[:, :2] * (0.85 + 0.3 * torch.rand(N, 1, 1, 1, 1, device=dev)) + 0.03 * torch.randn_like(x[:, :2])
    x[:, :2] = xy * seen
    def span(lo, hi):
        length = max(int((lo + (hi - lo) * float(torch.rand(()))) * T), 1)
        start = int(torch.randint(0, T - length + 1, ()))
        return slice(start, start + length)
    for i in range(N):
        if torch.rand(()) < p:
            part = PARTS[int(torch.randint(0, len(PARTS), ()))]; s = span(0.25, 1.0)
            if torch.rand(()) < 0.5:
                x[i][:, s, part] = 0
            else:
                block = x[i, :2][:, s, part]
                x[i, :2][:, s, part] = (block + 0.5 * torch.randn(2, 1, len(part), 1, device=dev) + 0.15 * torch.randn_like(block)) * (x[i, 2:3][:, s, part] > 0)
        if torch.rand(()) < p / 2:
            x[i][:, span(0.05, 0.25)] = 0
    return x


def main():
    p = argparse.ArgumentParser()
    p.add_argument("data")
    p.add_argument("--out", default="runs/exp")
    p.add_argument("--model", default="lstc", choices=["lstc", "shiftgcn", "tcn"])
    p.add_argument("--T", type=int, default=64)
    p.add_argument("--epochs", type=int, default=100)
    p.add_argument("--bs", type=int, default=32)
    p.add_argument("--lr", type=float, default=1e-3)
    p.add_argument("--wd", type=float, default=1e-4)
    p.add_argument("--label-smooth", type=float, default=0.1)
    p.add_argument("--mixup", type=float, default=0.0, help="Beta(a,a) mixup alpha, 0 = off")
    p.add_argument("--no-child", action="store_true", help="adult-only training condition")
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--device", help="cuda / mps / cpu (default: cuda if present, else cpu)")
    p.add_argument("--win", type=float, default=0, help="window length in seconds; 0 = one sample per whole clip")
    p.add_argument("--stride", type=float, default=0.5, help="window step in seconds (with --win)")
    p.add_argument("--falls", nargs="*", default=[], help="fall-time csv globs (with --win)")
    p.add_argument("--binary", action="store_true", help="normal / fall (every non-normal label counts as fall)")
    p.add_argument("--center", default="frame", choices=["frame", "window", "d"], help="input normalization, see skel.to_input")
    p.add_argument("--drop", type=float, default=0.0, help="occlusion augmentation strength (0 = off), see drop_joints")
    p.add_argument("--occ", type=float, default=0.0, help="mirror/scale/jitter + body-part occlusion with this probability, see augment")
    p.add_argument("--drop-coarse", type=float, default=0.0, help="drop TRAIN child fall clips whose fall label covers >= this share of the clip")
    p.add_argument("--skip-source", help="drop TRAIN rows whose source contains this text, e.g. hf224")
    p.add_argument("--ext", help="extra data folder evaluated as a whole (external test set) -> ext_preds.csv")
    a = p.parse_args()

    torch.manual_seed(a.seed); np.random.seed(a.seed)
    dev = a.device or ("cuda" if torch.cuda.is_available() else "cpu")
    if a.model == "lstc" and dev == "mps":
        sys.exit("LSTC-MDA gradients are wrong on the Mac GPU (checked with torch 2.15): use --device cpu or a CUDA GPU (Colab)")
    out = Path(a.out); out.mkdir(parents=True, exist_ok=True)
    json.dump(vars(a), open(out / "args.json", "w"), indent=1)

    falls = read_falls([f for g in a.falls for f in glob.glob(g)])
    classes = BINARY if a.binary else CLASSES
    n_cls = len(classes)
    def data(split, root=a.data, **kw):
        if a.win: return load_windows(root, split, a.win, a.stride, a.T, falls, classes=classes, center=a.center, **kw)
        return load_split(root, split, a.T, classes=classes, center=a.center, **kw)

    Xtr, ytr, rtr = data("train", child=not a.no_child, skip_source=a.skip_source)
    if a.drop_coarse:
        def times(c):
            d = np.load(Path(a.data) / "poses" / f"{c}.npz")
            return d["time_s"] if "time_s" in d.files else np.arange(len(d["keypoints"])) / float(d["fps"])
        bad = {c for c in {r["src_clip"] for r in rtr if r["age"] == "child"} if c in falls and coarse_fall(falls[c], times(c), a.drop_coarse)}
        keep = np.array([r["src_clip"] not in bad for r in rtr])
        Xtr, ytr, rtr = Xtr[keep], ytr[keep], [r for r, k in zip(rtr, keep) if k]
        print(f"dropped {len(bad)} coarsely labelled child fall clips ({int((~keep).sum())} windows)")
    Xva, yva, rva = data("val")
    if not len(Xtr): sys.exit("no train clips in labels.csv")
    win_sec = a.win or float(np.median([r["sec"] for r in rtr]))
    if not len(Xva):
        print("!! WARNING: no 'val' rows -> evaluating on TRAIN. Numbers below are a smoke test, not results.")
        Xva, yva, rva = data("train")
    print(f"{a.model} | train {len(Xtr)} {np.bincount(ytr, minlength=n_cls).tolist()} | val {len(Xva)} {np.bincount(yva, minlength=n_cls).tolist()} | {dev}")

    Xtr, ytr, Xva, yva_t = map(torch.from_numpy, (Xtr, ytr, Xva, yva))
    model = build_model(a.model, n_cls).to(dev)
    print(f"params: {sum(p.numel() for p in model.parameters()) / 1e6:.2f}M")
    opt = torch.optim.AdamW(model.parameters(), a.lr, weight_decay=a.wd)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, a.epochs)
    best, start, last = -1, 1, out / "last.pt"
    same = {k: v for k, v in vars(a).items() if k != "device"}
    if last.exists():   # interrupted run (shutdown, Colab disconnect): continue after the last finished epoch
        ck = torch.load(last, map_location="cpu")
        if ck["args"] != same: sys.exit(f"{last} was made with other options; delete it to start over")
        model.load_state_dict(ck["state"]); opt.load_state_dict(ck["opt"]); sched.load_state_dict(ck["sched"])
        best, start = ck["best"], ck["ep"] + 1
        kept = (out / "log.csv").read_text().splitlines(True)[:start]
        (out / "log.csv").write_text("".join(kept))
        print(f"resumed at epoch {start}")
    with open(out / "log.csv", "a" if start > 1 else "w", newline="") as f:
        log = csv.writer(f)
        if start == 1: log.writerow(["epoch", "train_loss", "val_loss", "val_macro_f1", f"val_{classes[-1]}_recall"])
        for ep in range(start, a.epochs + 1):
            model.train(); tot = 0
            for idx in torch.randperm(len(Xtr)).split(a.bs):
                if len(idx) < 2: continue  # BatchNorm needs >1 sample
                xb, yb = Xtr[idx].to(dev), nn.functional.one_hot(ytr[idx], n_cls).float().to(dev)
                xb = augment(drop_joints(xb, a.drop), a.occ)
                if a.mixup > 0:
                    lam = float(np.random.beta(a.mixup, a.mixup)); perm = torch.randperm(len(idx), device=dev)
                    xb, yb = lam * xb + (1 - lam) * xb[perm], lam * yb + (1 - lam) * yb[perm]
                loss = nn.functional.cross_entropy(model(xb), yb, label_smoothing=a.label_smooth)
                opt.zero_grad(); loss.backward()
                nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                opt.step(); tot += loss.item() * len(idx)
            sched.step()
            vloss, probs = run_eval(model, Xva, yva_t, dev)
            _, f1, rec = metrics(yva, probs)
            log.writerow([ep, f"{tot / len(Xtr):.4f}", f"{vloss:.4f}", f"{np.nanmean(f1):.4f}", f"{rec:.4f}"]); f.flush()
            if np.nanmean(f1) > best:
                best = np.nanmean(f1)
                save({"state": model.state_dict(), "model": a.model, "T": a.T, "win_sec": win_sec, "classes": classes, "center": a.center}, out / "best.pt")
            save({"state": model.state_dict(), "opt": opt.state_dict(), "sched": sched.state_dict(), "ep": ep, "best": float(best), "args": same}, last)
            if ep % 10 == 0 or ep == a.epochs:
                print(f"ep {ep:3d}  train {tot / len(Xtr):.3f}  val {vloss:.3f}  F1 {np.nanmean(f1):.3f}  {classes[-1]}-recall {rec:.3f}")

    model = load(out / "best.pt")
    _, probs = run_eval(model.to(dev), Xva, yva_t, dev)
    show("val (best checkpoint)", yva, probs, classes)
    save_preds(out / "val_preds.csv", rva, probs, classes)

    def external():   # whole other folder, minus people the model trained on
        Xs, ys, rs = data(None, a.ext)
        seen = {r["subject"] for r in rtr}
        keep = np.array([r["subject"] not in seen for r in rs], bool)
        print(f"ext: dropped {int((~keep).sum())} samples of subjects that are in train")
        return Xs[keep], ys[keep], [r for r, k in zip(rs, keep) if k]

    for name, (Xs, ys, rs) in [("test", data("test"))] + ([("ext", external())] if a.ext else []):
        if len(Xs):
            _, ps = run_eval(model, torch.from_numpy(Xs), torch.from_numpy(ys), dev)
            show(f"{name} ({a.ext})" if name == "ext" else name, ys, ps, classes); save_preds(out / f"{name}_preds.csv", rs, ps, classes)

    # self-check: the path Member D will call must agree with batch evaluation
    r0 = rva[0]
    d = np.load(Path(a.data) / "poses" / f"{r0.get('src_clip', r0['clip_id'])}.npz", allow_pickle=False)
    if a.win:   # feed predict() the same frames load_windows picked for this window
        one = predict(model.cpu(), d["keypoints"][window_frames(d, r0["t0"], a.win, a.T)], a.T / a.win)
    else:
        one = predict(model.cpu(), d["keypoints"], float(d["fps"]))
    assert one.shape == (n_cls,) and abs(one.sum() - 1) < 1e-4 and np.allclose(one, probs[0], atol=1e-3), "predict() != batch eval"
    last.unlink(missing_ok=True)
    print(f"\npredict() check OK (window = {win_sec:.1f}s) -> {out}/best.pt, val_preds.csv, log.csv")


if __name__ == "__main__":
    main()

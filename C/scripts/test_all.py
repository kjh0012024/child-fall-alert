"""Self-checks:  python scripts/test_all.py   (needs torch, numpy, pillow; no data)"""
import sys, tempfile
from pathlib import Path
import numpy as np
import torch
from PIL import Image

sys.path.insert(0, str(Path(__file__).parent))
from skel import to_input
from models import sshift, tshift, build_model
from pose_eval import evaluate
from rule_baseline import features, classify

# to_input: shape, hip at origin, torso length 1, scale/translation invariant
rng = np.random.default_rng(0)
kp = np.concatenate([rng.uniform(100, 400, (90, 17, 2)), np.ones((90, 17, 1))], -1).astype(np.float32)
x = to_input(kp, 64)
assert x.shape == (3, 64, 17, 1)
assert np.allclose(x[:2, :, 11:13, 0].mean(2), 0, atol=1e-4)
kp2 = kp.copy(); kp2[..., :2] = kp2[..., :2] * 2.5 + 37
assert np.allclose(to_input(kp2, 64), x, atol=1e-3)
kp3 = kp.copy(); kp3[:, 9, 2] = 0
assert (to_input(kp3, 64)[:, :, 9] == 0).all()                      # missing joint is zeroed
kp4 = kp.copy(); kp4[..., 2] = 0.37
assert np.array_equal(to_input(kp4, 64), x)                         # YOLO conf and 0/1 conf give the same input

# center="d": Member D's normalization, applied per window
body = np.ones((90, 17, 3), np.float32)
body[..., 0] = 200 + np.arange(17) * 2; body[..., 1] = 100 + np.arange(17) * 10
body[45:, :, 1] += 80                                               # drops half way
xd = to_input(body, 64, "d")
assert xd.shape == (3, 64, 17, 1) and xd[1, -1, 11, 0] - xd[1, 0, 11, 0] > 0.3      # the drop stays visible
moved = body.copy(); moved[..., :2] = moved[..., :2] * 2.5 + 37; moved[..., 2] = 0.8
assert np.allclose(to_input(moved, 64, "d"), xd, atol=1e-4)         # scale / position / confidence value invariant
gap = body.copy(); gap[10:14, 9, 2] = 0; gap[:, 10, 2] = 0
xg = to_input(gap, 64, "d")
assert (xg[:, :, 10] == 0).all() and (xg[2, :, 9] == 1).all()       # short gap filled, long gap stays missing
nose = body.copy(); nose[:, 0, 2] = 0                               # height chain broken: fallback, no crash
assert np.isfinite(to_input(nose, 64, "d")).all() and to_input(nose, 64, "d")[2].any()
assert not to_input(body * [1, 1, 0], 64, "d").any()

# occlusion augmentation: hides whole joint-frames only, leaves the rest and the input untouched
from train_cls import drop_joints
torch.manual_seed(0)
xin = torch.rand(256, 3, 64, 17, 1) + 1
before = xin.clone()
assert drop_joints(xin, 0) is xin
xo = drop_joints(xin, 0.3)
gone = (xo == 0).all(1)
assert torch.equal(xin, before) and torch.equal((xo == 0).any(1), gone) and torch.equal(xo[xo != 0], xin[xo != 0])
assert 0.10 < gone.float().mean() < 0.25, gone.float().mean()
assert (gone.float().mean((1, 2, 3)) < 0.02).any()                   # some samples stay (almost) clean

# Member B's child fall-time table names the clip column child_clip_id
from skel import read_falls
with tempfile.TemporaryDirectory() as td:
    f = Path(td) / "child.csv"
    f.write_text("child_clip_id,parent_clip_id,fall_from_s,fall_to_s\nc1,p1,1.5,2.5\nc2,p2,1.0,\n")
    assert read_falls([f]) == {"c1": (1.5, 2.5)}

# shift ops do what their docstrings say
t = torch.arange(2 * 5 * 6 * 7, dtype=torch.float32).view(2, 5, 6, 7)
s = sshift(t)
assert all(torch.equal(s[:, c, :, v], t[:, c, :, (v + c) % 7]) for c in range(5) for v in range(7))
ts = tshift(t, k=1)                                                # channel c shifted by (c % 3) - 1
assert torch.equal(ts[:, 1], t[:, 1]) and torch.equal(ts[:, 2, :-1], t[:, 2, 1:]) and torch.equal(ts[:, 0, 1:], t[:, 0, :-1])
assert (ts[:, 0, 0] == 0).all() and (ts[:, 2, -1] == 0).all()

for name in ("tcn", "shiftgcn"):
    assert build_model(name).eval()(torch.randn(2, 3, 64, 17, 1)).shape == (2, 3)

# rule baseline on hand-made torsos: upright / falls and gets up / falls and stays down
def clip(tilts):
    X = np.zeros((1, 3, len(tilts), 17, 1), np.float32)
    a = np.radians(tilts); X[0, 0, :, 5:7, 0] = np.sin(a)[:, None]; X[0, 1, :, 5:7, 0] = -np.cos(a)[:, None]
    return X
X = np.concatenate([clip([0] * 20), clip([0] * 5 + [90] * 5 + [0] * 10), clip([0] * 5 + [90] * 15)])
assert classify(features(X), 45, 0.05, 45).argmax(1).tolist() == [0, 1, 2]

# pose_eval: perfect prediction -> 0 error; 10px shift on a 100x100px box -> NME 0.1; missing person -> miss
with tempfile.TemporaryDirectory() as d:
    d = Path(d); [(d / n).mkdir() for n in ("img", "gt", "p0", "p1")]
    Image.new("RGB", (400, 200)).save(d / "img" / "a.png")
    k = np.tile([0.5, 0.5, 2], 17); k[2] = 1                           # joint 0 occluded
    gt = np.array([[0, .25, .5, .25, .5, *k], [0, .75, .5, .25, .5, *k]])   # two 100x100px people
    np.savetxt(d / "gt" / "a.txt", gt); np.savetxt(d / "p0" / "a.txt", np.c_[gt, [0.9, 0.9]])
    shifted = gt[:1].copy(); shifted[0, 5::3] += 10 / 400              # +10px in x, second person not detected
    np.savetxt(d / "p1" / "a.txt", shifted)
    r, people, miss = evaluate(d / "img", d / "gt", d / "p0")
    assert people == 2 and miss == 0 and r["all"][1] == 0 and r["multi-person"][0] == 34 and r["occluded joints"][0] == 2
    r, people, miss = evaluate(d / "img", d / "gt", d / "p1", child_pattern="a")
    assert miss == 0.5 and abs(r["all"][1] - 0.1) < 1e-6 and r["all"][2] == 1.0 and "child" in r and "adult" not in r

print("all checks passed")

# window labelling: fall at 10-12s, 3s windows
from skel import window_label
assert window_label("normal", None, 0, 3) == "normal"
assert window_label("light_fall", (10, 12), 6, 9) == "normal"          # before the fall
assert window_label("light_fall", (10, 12), 9.5, 12.5) == "light_fall"  # holds the whole fall
assert window_label("light_fall", (10, 12), 11, 14) == "light_fall"     # holds exactly half
assert window_label("light_fall", (10, 12), 11.5, 14.5) is None         # mostly after the fall
assert window_label("light_fall", (10, 12), 13, 16) is None             # after the fall
print("window checks passed")

# macro-F1 ignores a class that appears in neither truth nor prediction; recall is nan with no dangerous truth
from train_cls import metrics
cm, f1, rec = metrics(np.array([0, 0, 1]), np.eye(3)[[0, 0, 1]])
assert np.isnan(f1[2]) and np.nanmean(f1) == 1.0 and np.isnan(rec)
cm, f1, rec = metrics(np.array([0, 1, 1]), np.eye(2)[[0, 1, 0]])
assert cm.shape == (2, 2) and rec == 0.5
print("metric checks passed")

from skel import BINARY, CLASSES, as_class, read_falls
assert as_class("light_fall", BINARY) == "fall" and as_class("normal", BINARY) == "normal" and as_class("light_fall", CLASSES) == "light_fall"
assert build_model("tcn", 2).eval()(torch.randn(2, 3, 64, 17, 1)).shape == (2, 2)
with tempfile.TemporaryDirectory() as d:
    f = Path(d) / "f.csv"; f.write_text("clip_id,fall_from_s,fall_to_s\na,,\nb,1.0,2.5\n")
    assert read_falls([f]) == {"b": (1.0, 2.5)}                      # empty times are skipped, not a crash
print("binary / fall-time checks passed")

from rule_baseline import window_features
w = np.zeros((64, 17, 3), np.float32); w[..., 2] = 1; w[:, 5:7, :2] = (100, 100); w[:, 11:13, :2] = (100, 150)
assert window_features(w, 3.0) == (0.0, 0.0)                                   # standing still
w[32:, 11:13, 1] = 250; w[32:, 5:7, :2] = (50, 250)                            # pelvis drops 2 torso lengths, torso horizontal
tilt, drop = window_features(w, 3.0)
assert abs(tilt - 90) < 1 and drop > 1
print("rule window checks passed")

moved = kp.copy(); moved[45:, :, 1] += 80                                       # whole body drops half way
assert np.allclose(to_input(moved, 64), to_input(kp, 64), atol=1e-3)           # per-frame centring cannot see it
assert not np.allclose(to_input(moved, 64, "window"), to_input(kp, 64, "window"), atol=1e-3)
assert np.allclose(to_input(kp2, 64, "window"), to_input(kp, 64, "window"), atol=1e-3)   # still scale/shift invariant
print("centring checks passed")

from judge import judge, clip_label


def track(*parts):                                          # (seconds, "up" | "down" | "lost") at 10 fps
    frames = []
    for sec, kind in parts:
        f = np.zeros((int(sec * 10), 17, 3), np.float32)
        if kind != "lost":
            f[..., 2] = 1
            if kind == "up": f[:, :5, :2] = (100, 80); f[:, 5:11, :2] = (100, 100); f[:, 11:13, :2] = (100, 150); f[:, 13:, :2] = (100, 250)
            elif kind == "fours": f[:, :5, :2] = (20, 190); f[:, 5:11, :2] = (50, 190); f[:, 11:13, :2] = (100, 195); f[:, 13:, :2] = (150, 250)
            else: f[:, :5, :2] = (20, 240); f[:, 5:11, :2] = (50, 240); f[:, 11:13, :2] = (100, 245); f[:, 13:, :2] = (200, 250)
        frames.append(f)
    kp = np.concatenate(frames)
    return kp, np.arange(len(kp)) / 10


fire = lambda w, sec: float((w[-1, 5, 1] > 200) or (w[:, 5, 1].max() > 200))      # stand-in detector: someone went down
run = lambda *parts: clip_label(judge(*track(*parts), fire, 3.0))
assert run((8, "up")) == "normal"
assert run((4, "up"), (6, "down")) == "dangerous_fall"
assert run((4, "up"), (2, "down"), (5, "up")) == "light_fall"
assert run((4, "up"), (3, "down"), (4, "fours")) == "light_fall"    # starts rising within 5 s, upright much later
assert run((4, "up"), (7, "down"), (3, "fours")) == "dangerous_fall"  # starts rising only after 5 s
assert run((4, "up"), (3, "down")) == "check"                      # recording ends before 5 s
assert run((4, "up"), (1, "down"), (7, "lost")) == "check"         # cannot see the person
print("5-second judge checks passed")

from judge import LiveJudge


def live(*parts):                                           # the same frames one at a time -> (labels during, labels at close)
    j, during = LiveJudge(fire, 3.0), []
    for ti, k in zip(*track(*parts)[::-1]): during += j.add(ti, k)
    return during, j.close()


for parts in ([(8, "up")], [(4, "up"), (6, "down")], [(4, "up"), (2, "down"), (5, "up")], [(4, "up"), (3, "down"), (4, "fours")],
              [(4, "up"), (7, "down"), (3, "fours")], [(4, "up"), (3, "down")], [(4, "up"), (1, "down"), (7, "lost")],
              [(4, "up"), (2, "down"), (6, "up"), (2, "down"), (8, "up")], [(30, "up"), (8, "down")]):
    during, at_end = live(*parts)
    assert [e["label"] for e in during + at_end] == [e["label"] for e in judge(*track(*parts), fire, 3.0)], parts
during, at_end = live((4, "up"), (20, "down"))
assert [e["label"] for e in during] == ["dangerous_fall"] and not at_end    # alarm while still lying, only once
print("live judge checks passed")

from skel import fill_missing
from train_cls import augment, SWAP
a = np.zeros((3, 17, 3), np.float32); a[0, 0] = (0, 0, 1); a[2, 0] = (4, 2, 1); a[:, 1] = (1, 1, 1)
b = fill_missing(a); assert tuple(b[1, 0, :2]) == (2, 1) and (b[..., 2] > 0).all() and (a[1, 0] == 0).all()
torch.manual_seed(0); x = torch.rand(40, 3, 64, 17, 1); x[:, 2] = 1; x0 = x.clone()
assert augment(x, 0) is x
y = augment(x, 1.0)
assert y.shape == x.shape and torch.equal(x, x0) and torch.isfinite(y).all()
gone = y[:, 2] == 0
assert gone.any() and (y[:, 0][gone] == 0).all() and (y[:, 1][gone] == 0).all()
assert set(torch.unique(y[:, 2]).tolist()) == {0.0, 1.0} and [SWAP[i] for i in SWAP] == list(range(17))
print("augmentation and joint filling checks passed")

from skel import to_input                                  # one hidden hip / both hips must not move the origin to (0, 0)
person = np.zeros((8, 17, 3), np.float32); person[:] = (500, 400, 1)
person[:, 5], person[:, 6], person[:, 11], person[:, 12] = (480, 300, 1), (520, 300, 1), (490, 400, 1), (510, 400, 1)
for hidden in ([11], [12], [11, 12], [5, 11], [5, 6, 11, 12]):
    k = person.copy(); k[:, hidden] = 0; v = to_input(k, 8)
    assert np.abs(v[:2]).max() < 4 and (v[:2][:, :, hidden] == 0).all(), (hidden, np.abs(v[:2]).max())
assert np.allclose(to_input(person, 8)[:2, 0, 5, 0], (-0.2, -1.0), atol=1e-5) and not to_input(person * 0, 8).any()
k = person.copy(); k[3, [11, 12]] = 0; assert np.allclose(to_input(k, 8)[:, 3, 5], to_input(person, 8)[:, 3, 5])
print("hidden-hip normalization checks passed")

# coarse fall labels, and "window" centring keeps the body's descent that "frame" centring removes
from skel import coarse_fall, to_input as _ti
assert coarse_fall((0.0, 5.0), np.arange(0, 5.01, 0.5), 0.9) and not coarse_fall((1.0, 2.0), np.arange(0, 5.01, 0.5), 0.9)
_k = np.zeros((8, 17, 3), np.float32); _k[:, :, 2] = 1; _k[:, [5, 6], 1] = -10; _k[:, :, 1] += np.arange(8)[:, None] * 5
assert np.allclose(_ti(_k, 8, "frame")[1, :, 11, 0], 0) and _ti(_k, 8, "window")[1, -1, 11, 0] > 1
print("coarse-label and centring checks ok")

# ensemble detector: mean of the models; a firing rule forces the alarm
from judge import combine
_two = [lambda w, s: 0.1, lambda w, s: 0.5]
assert abs(combine(_two)(None, 3) - 0.3) < 1e-9 and combine(_two, lambda w, s: 1)(None, 3) == 1.0 and abs(combine(_two, lambda w, s: 0)(None, 3) - 0.3) < 1e-9
print("ensemble detector checks ok")

# lying safety net: alarm after 5 s lying (also while hidden), once; standing up re-arms; short lying stays silent
from judge import LyingWatch
def _pose(kind):
    k = np.zeros((17, 3), np.float32)
    if kind != "gone":
        k[:, 2] = 1; k[[11, 12], :2] = (100, 200); k[[5, 6], :2] = (100, 100) if kind == "up" else (200, 200)
    return k
def _run(plan):
    w, t, got = LyingWatch(), 0.0, []
    for kind, sec in plan:
        for _ in range(int(round(sec * 10))):
            e = w.add(round(t, 1), _pose(kind)); t += 0.1
            if e: got.append(round(e["detected_s"], 1))
    return got
assert _run([("up", 2), ("lie", 8)]) == [7.0] and _run([("up", 2), ("lie", 4), ("up", 3)]) == []
assert _run([("up", 1), ("lie", 1), ("gone", 6)]) == [6.0] and _run([("lie", 6), ("up", 1), ("lie", 6)]) == [5.0, 12.0]
assert _run([("up", 1), ("lie", 0.1), ("up", 8)]) == [] and _run([("lie", 3), ("up", 0.2), ("lie", 3)]) == [5.0]
print("lying safety net checks ok")

# alarm channel: first alarm always, repeats held back, emergency overrides, lying speaks once per episode
from judge import Alarms
_a = Alarms(emergency=0.7, cooldown=10)
_lv = lambda r: r and r["level"]
assert [_lv(_a.suspect(t, p, g)) for t, p, g in ((3, .3, False), (6, .4, False), (7, .9, False), (9, .95, False), (14, .3, False), (18, .3, False))] == ["caution", None, "emergency", None, None, "caution"]
_a = Alarms(cooldown=1)
assert [_lv(_a.suspect(t, .3, g)) for t, g in ((3, True), (6, True), (9, True), (12, False), (15, True))] == ["caution", None, None, "caution", "caution"]
_e = lambda label, down: dict(label=label, lying_s=down, detected_s=1.0, rise_s=None)
assert _a.judged(_e("long_lying", 20.0))["level"] == "emergency" and _a.judged(_e("dangerous_fall", 21.0))["level"] == "info"
assert _a.judged(_e("dangerous_fall", 60.0))["level"] == "emergency" and _a.judged(_e("check", 70.0))["level"] == "caution"
assert _a.judged(_e("light_fall", None))["label"] == "not_lying" and _a.judged(_e("light_fall", 5.0))["level"] == "info"
_d = combine([lambda w, s: 0.3], lambda w, s: 1)
assert _d(None, 3) == 1.0 and abs(_d.model_p - 0.3) < 1e-9
assert _lv(Alarms().suspect(3, 0.99, False)) == "caution"      # default: only lying raises an emergency
print("alarm channel checks ok")

# down-or-gone after a suspected fall: needs a suspicion, counts hidden frames, upright cancels, once per stretch
from judge import DownWatch
def _down(plan, suspects):
    w, t, got = DownWatch(), 0.0, []
    for kind, sec in plan:
        for _ in range(int(round(sec * 10))):
            now = round(t, 1); e = w.add(now, _pose(kind), [x for x in suspects if abs(x - now) < 0.05]); t += 0.1
            if e: got.append(round(e["detected_s"], 1))
    return got
assert _down([("up", 3), ("gone", 8)], [4.0]) == [8.0] and _down([("up", 3), ("gone", 8)], []) == []
assert _down([("up", 3), ("lie", 3), ("up", 5)], [4.0]) == [] and _down([("up", 3), ("gone", 8)], [10.0]) == [10.0]
assert _down([("up", 10), ("gone", 8)], [2.0]) == [] and _down([("up", 3), ("gone", 4), ("up", 0.2), ("gone", 4)], [4.0]) == [8.0]
assert Alarms().judged(dict(label="down_after_fall", lying_s=3.0, detected_s=8.0, rise_s=None))["level"] == "emergency"
print("down-after-fall checks ok")

# collapsed torso (shoulders on the hips) or no scale at all must give bounded inputs, not 2e8
from skel import MAX_INPUT
_k = np.zeros((16, 17, 3), np.float32); _k[..., 2] = 1; _k[..., :2] = np.random.default_rng(1).uniform(100, 400, (16, 17, 2)); _k[:, [5, 6, 11, 12], :2] = 200
for _c in ("frame", "window"):
    assert 0 < np.abs(_ti(_k, 16, _c)[:2]).max() <= MAX_INPUT
_n = _k.copy(); _n[..., :2] /= 640                                   # normalised coordinates give the same input
assert np.allclose(_ti(_n, 16), _ti(_k, 16), atol=1e-3)
_one = np.zeros((16, 17, 3), np.float32); _one[::2, 0] = (100, 100, 1); _one[1::2, 10] = (300, 400, 1); _one[:, [11, 12]] = 0; _one[0, [11, 12]] = (50, 50, 1)
assert np.abs(_ti(_one, 16)[:2]).max() == 0 or np.abs(_ti(_one, 16)[:2]).max() <= MAX_INPUT
assert np.isfinite(_ti(np.zeros((16, 17, 3), np.float32), 16)).all()
print("collapsed-torso checks ok")

# three-label channel: only light/dangerous come out; check counts as dangerous; light repeats are held back
from judge import ThreeLabels
_t = ThreeLabels(10); _ev = lambda label, at, down=None: dict(label=label, detected_s=at, lying_s=down, rise_s=None)
_out = [_t.add(_ev(*x)) for x in (("light_fall", 3), ("light_fall", 7), ("light_fall", 14), ("dangerous_fall", 15, 16.0), ("long_lying", 21, 16.5), ("check", 40, 41.0))]
assert [o and o["label"] for o in _out] == ["light_fall", None, "light_fall", "dangerous_fall", None, "dangerous_fall"]
print("three-label checks ok")

"""Draft 3-class decision: fall detector (classifier or rule) + 5 second lying check.

  python scripts/judge.py DATA [DATA2 ...] --weights runs_a09/x/best.pt --expected data/judge_expected.csv --out runs_judge/x
  python scripts/judge.py DATA --rule runs_a09/rule/args.json ...        # rule detector instead of the classifier

Team definition: no fall = normal / fell and got up within 5 s = light_fall / fell and stayed lying 5 s = dangerous_fall.
Sitting up counts as getting up. The 5 s run from lying onset until the person STARTS to leave the lying posture.
"check" = cannot decide (recording ended or person not visible for most of the 5 s) -> ask the manager.
For Member D to take over or replace; thresholds are fixed by hand, not tuned.
"""
import argparse, csv, json, sys
from pathlib import Path
import numpy as np

sys.path.insert(0, str(Path(__file__).parent))
from skel import window_frames

LABELS = ["normal", "light_fall", "dangerous_fall", "check"]
# The deployed detector (paths relative to the project folder): 3-run average OR the rule, alarm above 0.2.
# Chosen on validation data on 2026-11-30; test evaluation the same day: REPORT_C.md section 12.
# emergency=None: the loud alarm level comes ONLY from 5 s of lying (user decision 2026-11-30); a number would also
# raise it at once for a classifier score that high. cooldown: seconds between repeats of an alarm.
DEPLOY = dict(weights=[f"deploy/vocc_occ_s{s}.pt" for s in range(3)], thr=0.2, or_rule="deploy/rule_args.json",
              emergency=None, cooldown=10.0)


def posture(kp, tilt_deg=50.0):
    """(T,17,3) -> per frame 1 lying (torso tilted past tilt_deg) / 0 upright, incl. sitting / -1 unknown."""
    seen = (kp[:, [5, 6, 11, 12], 2] > 0).all(1)
    v = kp[:, 5:7, :2].mean(1) - kp[:, 11:13, :2].mean(1)
    tilt = np.degrees(np.arctan2(np.abs(v[:, 0]), -v[:, 1]))
    # shortcut: lying with the feet towards the camera looks upright in 2D; needs another cue or camera angle
    return np.where(~seen, -1, (tilt > tilt_deg).astype(int))


def rise_start(kp, t, lying, margin=0.35, sustain=0.5):
    """Time the shoulders start lifting off the lowest body point after `lying` (hands-and-knees counts), or None.
    Lift is measured in torso lengths against the lowest level seen so far; uses past frames only.
    margin = smallest of 0.2/0.35/0.5/... with no false alarm in 97 tagged lying segments of UP-Fall train subjects."""
    seen = (kp[:, [5, 6, 11, 12], 2] > 0).all(1)
    if not seen.any(): return None
    sh = kp[:, 5:7, :2].mean(1)
    torso = np.linalg.norm(sh - kp[:, 11:13, :2].mean(1), axis=1)
    before = seen & (posture(kp) == 0) & (t <= lying)
    ref = max(torso[before].max() if before.any() else np.median(torso[seen]), 1e-6)
    low = np.where(kp[..., 2] > 0, kp[..., 1], -np.inf).max(1)
    lift = np.where(seen, (low - sh[:, 1]) / ref, np.nan)
    floor, begin = np.inf, None
    for i in np.where((t >= lying) & seen)[0]:
        now = np.nanmedian(lift[(t > t[i] - 0.5) & (t <= t[i]) & (t >= lying)])
        floor = min(floor, now)
        if now - floor <= margin: begin = None; continue
        begin = t[i] if begin is None else begin
        if t[i] - begin >= sustain - 1e-6: return float(begin)
    return None


def first_run(state, t, value, start, sec):
    """Time at which `value` first holds for `sec` seconds, searching from `start`; None if never."""
    begin = None
    for s, ti in zip(state, t):
        if ti < start: continue
        if s != value: begin = None; continue
        begin = ti if begin is None else begin
        if ti - begin >= sec - 1e-6: return float(begin)
    return None


def decide(kp, t, t0, end, resume, stride=0.5, hold=5.0, sustain=0.5, final=True):
    """Label the detection in window t0..end -> (event, time to look for the next fall; None = once upright again).
    final=False (live use): returns None while the frames so far cannot settle the label yet."""
    state = posture(kp)
    lying = first_run(state, t, 1, max(t0, resume), 0.3)
    if lying is None or lying > end + 3.0:                          # fell but never ended up lying
        if not final and lying is None and t[-1] < end + 3.3: return None
        return dict(detected_s=float(end), lying_s=None, rise_s=None, label="light_fall"), end + (end - t0)
    up = first_run(state, t, 0, lying, sustain)
    rise = min((x for x in (up, rise_start(kp, t, lying, sustain=sustain)) if x is not None), default=None)
    span = (t >= lying) & (t <= lying + hold)
    if rise is not None and rise - lying < hold: label = "light_fall"
    elif not final and t[-1] - lying < hold + sustain: return None  # a rise begun just before 5 s is confirmed late
    elif t[-1] - lying < hold - 1e-6 or (state[span] == -1).mean() > 0.5: label = "check"
    else: label = "dangerous_fall"
    event = dict(detected_s=float(end), lying_s=lying, rise_s=rise, label=label)
    return event, None if up is None else max(up + sustain, end) + stride


def judge(kp, t, detector, win, thr=0.5, stride=0.5, hold=5.0, sustain=0.5):
    """One person's track -> list of events dict(detected_s, lying_s, label). detector(window_kp (64,17,3), win) -> p_fall.
    Causal in effect: each decision uses frames only up to the moment it is made."""
    t = np.asarray(t, float)
    d = {"keypoints": kp, "time_s": t}
    events, resume = [], t[0]
    for t0 in np.arange(t[0], t[-1] - win + 1e-6, stride):
        end = t0 + win
        if end < resume or detector(kp[window_frames(d, t0, win, 64)], win) <= thr: continue
        event, resume = decide(kp, t, t0, end, resume, stride, hold, sustain)
        events.append(event)
        if resume is None: break                                    # offline: never upright again, still the same event
    return events


class LiveJudge:
    """judge() fed frame by frame, for ONE track: add(time, keypoints (17,3)) -> list of newly decided events."""

    def __init__(self, detector, win, thr=0.5, stride=0.5, hold=5.0, sustain=0.5, keep=20.0):
        self.detector, self.win, self.thr, self.stride, self.hold, self.sustain, self.keep = detector, win, thr, stride, hold, sustain, keep
        self.t, self.kp = [], []
        self.start, self.k, self.resume, self.pending, self.down, self.check_at = None, 0, None, None, None, 0.0
        self.scores, self.scored, self.suspects = {}, 0, []        # every window is scored once, as soon as it is full

    def add(self, time, keypoints):
        if self.start is None: self.start = self.resume = float(time)
        self.t.append(float(time)); self.kp.append(np.asarray(keypoints, np.float32))
        self._score()
        return self._step(final=False)

    def _score(self):
        """Score each new window and note the suspicious ones in self.suspects (also while a fall is being judged):
        (window end, classifier probability, person not found during the last second)."""
        t = np.asarray(self.t); kp = None
        while self.start + self.scored * self.stride + self.win <= t[-1] + 1e-6:
            t0 = self.start + self.scored * self.stride
            kp = np.stack(self.kp) if kp is None else kp
            window = kp[window_frames({"keypoints": kp, "time_s": t}, t0, self.win, 64)]
            s = self.detector(window, self.win)
            self.scores[self.scored] = s; self.scored += 1
            if s > self.thr:
                gone = not (window[-max(int(64 / self.win), 1):, :, 2] > 0).any()
                self.suspects.append((float(t0 + self.win), float(getattr(self.detector, "model_p", s)), gone))

    def close(self):
        """The track ended: settle whatever is still open."""
        return self._step(final=True) if self.t else []

    def _step(self, final):
        t, kp, events = np.asarray(self.t), None, []
        while True:
            if self.down is not None:                               # after a fall: wait until upright again
                lying, end = self.down
                kp = np.stack(self.kp) if kp is None else kp
                up = first_run(posture(kp), t, 0, lying, self.sustain)
                if up is None: break
                self.resume, self.down = max(up + self.sustain, end) + self.stride, None
            if self.pending is None:
                t0 = self.start + self.k * self.stride
                if t0 + self.win > t[-1] + 1e-6: break
                self.k += 1
                if t0 + self.win < self.resume: continue
                if self.scores.pop(self.k - 1) <= self.thr: continue
                self.pending, self.check_at = (t0, t0 + self.win), 0.0
            if not final and t[-1] < self.check_at: break
            kp = np.stack(self.kp) if kp is None else kp
            result = decide(kp, t, *self.pending, self.resume, self.stride, self.hold, self.sustain, final)
            if result is None: self.check_at = t[-1] + 0.2; break    # look again in 0.2 s
            event, resume = result
            events.append(event)
            if resume is None: self.down = (event["lying_s"], self.pending[1])
            else: self.resume = resume
            self.pending = None
        if self.pending is None:                                    # keep memory and CPU bounded
            old = int(np.searchsorted(t, t[-1] - self.keep))
            if old: del self.t[:old], self.kp[:old]
        return events


class LyingWatch:
    """Safety net that needs no fall detector: ONE track lying for `hold` seconds raises an alarm, once per episode.
    Only an upright posture held for `sustain` s ends an episode; frames where the person cannot be judged (hidden,
    lost) keep the clock running, because a missed alarm costs more than a false one.
    shortcut: naps and floor play alarm too, and lying with the feet toward the camera looks upright (see posture)."""

    def __init__(self, hold=5.0, start=0.3, sustain=0.5):
        self.hold, self.start, self.sustain = hold, start, sustain
        self.first = self.begin = self.up = None
        self.alarmed = False

    def add(self, time, keypoints):
        s = posture(np.asarray(keypoints)[None])[0]
        if s == 1:
            self.up = None
            if self.first is None: self.first = time
            if time - self.first >= self.start - 1e-6: self.begin = self.first    # long enough not to be one bad frame
        elif s == 0:
            if self.begin is None: self.first = None
            self.up = time if self.up is None else self.up
            if time - self.up >= self.sustain - 1e-6: self.first = self.begin = None; self.alarmed = False
        if self.begin is None or self.alarmed or time - self.begin < self.hold - 1e-6: return None
        self.alarmed = True
        return dict(detected_s=float(time), lying_s=float(self.begin), rise_s=None, label="long_lying")


class Alarms:
    """What ONE person's alarm channel says. Two levels: caution (score or rule above the threshold) and emergency
    (lying 5 s; also a classifier score >= `emergency` when that is set). Repeats are held back; the first never is:
    - a level repeats only after `cooldown` s, and an emergency also quiets later cautions for that long;
    - while the person stays missing, only the first suspicion speaks;
    - lying alarms (낙상 / 5초 이상 누움) always speak, once per lying episode;
    - judgements that raise no alarm are logged as level "info"."""

    def __init__(self, emergency=None, cooldown=10.0):
        self.emergency, self.cooldown = emergency, cooldown
        self.last = {"caution": -1e9, "emergency": -1e9}
        self.told_gone, self.lying_told = False, []

    def suspect(self, time, p, gone):
        if not gone: self.told_gone = False
        level = "emergency" if self.emergency is not None and p >= self.emergency else "caution"
        if (gone and self.told_gone) or time - self.last[level] < self.cooldown - 1e-6: return None
        if level == "caution" and time - self.last["emergency"] < self.cooldown - 1e-6: return None
        self.last[level] = time; self.told_gone = self.told_gone or gone
        return dict(level=level, label="fall_suspected", score=round(p, 3), detected_s=time, lying_s=None, rise_s=None)

    def judged(self, event):
        label, down = event["label"], event["lying_s"]
        if label in ("dangerous_fall", "long_lying", "down_after_fall"):
            if any(abs(down - x) < 3.0 for x in self.lying_told): return dict(event, level="info")   # same episode
            self.lying_told.append(down)
            return dict(event, level="emergency")
        if label == "check": return dict(event, level="caution")           # could not see the person: ask someone
        if down is None: return dict(event, level="info", label="not_lying")   # suspected, never seen lying
        return dict(event, level="info")


class DownWatch:
    """For falls that end out of sight (behind furniture): after a suspected fall, ONE track that is not seen upright
    for `hold` seconds raises an alarm, whether it is seen lying or not seen at all. Once per such stretch.
    A suspicion counts from `back` seconds before the stretch began. Upright for `sustain` seconds ends the stretch.
    shortcut: "upright" comes later than "starts to rise" (the team's 5 s end), so slow recoveries alarm too; walking
    out of view right after a suspicion also alarms."""

    def __init__(self, hold=5.0, sustain=0.5, back=3.0):
        self.hold, self.sustain, self.back = hold, sustain, back
        self.begin = self.up = None
        self.told, self.suspected = False, []

    def add(self, time, keypoints, suspicions=()):
        """suspicions: times of suspected falls that became known with this frame (LiveJudge.suspects[i][0])."""
        self.suspected += list(suspicions)
        if posture(np.asarray(keypoints)[None])[0] == 0:
            self.up = time if self.up is None else self.up
            if time - self.up >= self.sustain - 1e-6: self.begin, self.told = None, False
        else:
            self.up = None
            if self.begin is None: self.begin = time
        oldest = (time if self.begin is None else self.begin) - self.back
        self.suspected = [x for x in self.suspected if x >= oldest]
        if self.begin is None or self.told or time - self.begin < self.hold - 1e-6: return None
        if not any(x <= time for x in self.suspected): return None
        self.told = True
        return dict(detected_s=float(time), lying_s=float(self.begin), rise_s=None, label="down_after_fall")


class ThreeLabels:
    """ONE person's channel for an app that knows only 정상 / 경미한 낙상 / 낙상: final judgements, nothing in between.
    No line means 정상. "check" (seen lying, then hidden: cannot rule out that the person is still down) counts as 낙상.
    A suspected fall that was never seen lying stays 경미한 낙상, as the judge scores it. The same person's 경미한 낙상
    repeats only after `cooldown` s; 낙상 is never held back (once per lying episode)."""

    def __init__(self, cooldown=10.0):
        self.cooldown, self.light, self.down = cooldown, -1e9, []

    def add(self, event):
        if event["label"] == "light_fall":
            if event["detected_s"] - self.light < self.cooldown - 1e-6: return None
            self.light = event["detected_s"]
            return dict(event, label="light_fall")
        at = event["lying_s"] if event["lying_s"] is not None else event["detected_s"]
        if any(abs(at - x) < 3.0 for x in self.down): return None
        self.down.append(at)
        return dict(event, label="dangerous_fall")


def combine(parts, rule=None):
    """parts [fn(window_kp, sec) -> p_fall], averaged; the rule baseline, when given and firing, forces an alarm.
    detector.model_p keeps the classifiers' own average of the last call (the rule never raises the alarm level)."""
    def detector(window, sec):
        detector.model_p = float(np.mean([f(window, sec) for f in parts]))
        if rule and rule(window, sec) > 0.5: return 1.0
        return detector.model_p
    return detector


def make_detector(weights=(), rule=None, or_rule=None):
    """Classifier(s) (several -> mean probability), optionally OR-ed with a rule; or the rule alone. -> (window s, fn)"""
    by_rule = win = None
    if rule or or_rule:
        from rule_baseline import classify_window, window_features
        th = json.load(open(rule or or_rule))
        by_rule = lambda w, sec: classify_window(np.array([window_features(w, sec)]), th["t_tilt"], th["t_drop"], th["both"])[0, 1]
        if rule: return th["win"], by_rule
    from train_cls import load, predict
    models = [load(f) for f in weights]
    assert all(m.classes == ["normal", "fall"] for m in models), "needs --binary classifiers"
    win = models[0].win_sec
    assert all(m.win_sec == win for m in models) and (by_rule is None or th["win"] == win), "window lengths differ"
    return win, combine([lambda w, sec, m=m: predict(m, w, len(w) / sec)[1] for m in models], by_rule)


def clip_label(events):
    found = {e["label"] for e in events}
    if "long_lying" in found: return "dangerous_fall"               # same 5 s criterion as the team's dangerous fall
    return next((c for c in ("dangerous_fall", "check", "light_fall") if c in found), "normal")


def main():
    p = argparse.ArgumentParser()
    p.add_argument("data", nargs="+")
    g = p.add_mutually_exclusive_group(required=True)
    g.add_argument("--weights", nargs="+", help="one or several classifiers (probabilities are averaged)")
    g.add_argument("--rule", help="args.json written by rule_baseline.py --binary")
    p.add_argument("--expected", required=True, help="csv: clip_id, expected, in_train_subject, basis")
    p.add_argument("--out", default="runs_judge/exp")
    p.add_argument("--thr", type=float, default=0.5, help="alarm threshold of the classifier")
    p.add_argument("--or-rule", help="with --weights: also alarm when this rule baseline (args.json) fires")
    p.add_argument("--lying-alarm", action="store_true", help="also alarm on 5 s of lying, with or without a detected fall")
    a = p.parse_args()
    win, detector = make_detector(a.weights or (), a.rule, a.or_rule)

    rows = []
    for e in csv.DictReader(open(a.expected, encoding="utf-8-sig")):
        f = next((Path(r) / "poses" / f"{e['clip_id']}.npz" for r in a.data if (Path(r) / "poses" / f"{e['clip_id']}.npz").exists()), None)
        assert f, f"{e['clip_id']}.npz not found in {a.data}"
        d = np.load(f, allow_pickle=False)
        kp = d["keypoints"]; t = d["time_s"] if "time_s" in d.files else np.arange(len(kp)) / float(d["fps"])
        ev = judge(kp, t, detector, win, thr=a.thr)
        if a.lying_alarm:
            watch = LyingWatch()
            ev += [x for x in (watch.add(ti, k) for ti, k in zip(t, kp)) if x]
        rows.append({**e, "predicted": clip_label(ev), "events": json.dumps(ev)})

    cm = np.zeros((3, 4), int)
    for r in rows: cm[LABELS.index(r["expected"]), LABELS.index(r["predicted"])] += 1
    tp = np.diag(cm[:, :3]); denom = cm.sum(1) + cm[:, :3].sum(0)
    f1 = np.where(denom > 0, 2 * tp / np.maximum(denom, 1), np.nan)
    rec = cm[2, 2] / cm[2].sum() if cm[2].sum() else np.nan
    report = [f"clips={len(rows)}  3-class macro-F1={np.nanmean(f1):.3f}  dangerous_fall recall={rec:.3f}  "
              f"(dangerous or check={(cm[2, 2] + cm[2, 3]) / max(cm[2].sum(), 1):.3f})",
              "F1: " + ", ".join(f"{c} {v:.3f}" for c, v in zip(LABELS, f1)),
              "rows = expected, cols = " + ", ".join(LABELS)] + [f"  {LABELS[i]:15}{cm[i]}" for i in range(3)]
    out = Path(a.out); out.mkdir(parents=True, exist_ok=True)
    (out / "summary.txt").write_text("\n".join(report) + "\n")
    with open(out / "clips.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0])); w.writeheader(); w.writerows(rows)
    print("\n".join(report))
    for r in rows:
        if r["expected"] != r["predicted"]: print(f"  miss {r['clip_id']:28} expected {r['expected']:15} got {r['predicted']}")


if __name__ == "__main__":
    main()

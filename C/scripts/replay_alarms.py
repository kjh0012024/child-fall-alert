"""Feed stored joints through the live judgement and alarm channel, without a camera.

  python scripts/replay_alarms.py LOG.npz                 # a run saved by live.py --log-poses
  python scripts/replay_alarms.py clip.npz [clip.npz ...] # pose files (keypoints, time_s or fps), one person each
Add --lying-alarm (5 s lying) and/or --down-alarm (not upright 5 s after a suspected fall) to include those.
"""
import sys
from pathlib import Path
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from judge import DEPLOY, Alarms, DownWatch, LiveJudge, LyingWatch, make_detector

ROOT = Path(__file__).resolve().parent.parent


def replay(kp, t, win, detector, lying=False, down=False):
    """-> (judgement events, alarm records) for one person's frames."""
    person, watch, channel = LiveJudge(detector, win, thr=DEPLOY["thr"]), LyingWatch(), Alarms(DEPLOY["emergency"], DEPLOY["cooldown"])
    events, alarms, gone = [], [], DownWatch()
    for ti, k in zip(t, kp):
        new = person.add(ti, k); events += new
        d = gone.add(ti, k, [s[0] for s in person.suspects])
        alarms += [channel.suspect(*s) for s in person.suspects]; person.suspects.clear()
        alarms += [channel.judged(e) for e in new]
        if down and d: alarms.append(channel.judged(d))
        e = watch.add(ti, k)
        if lying and e: alarms.append(channel.judged(e))
    last = person.close(); events += last; alarms += [channel.judged(e) for e in last]
    return events, [x for x in alarms if x]


def tracks(path):
    d = np.load(path, allow_pickle=False)
    if "found" in d.files:                # a live.py log; pose files may carry a per-frame track_id of their own
        for i in np.unique(d["track_id"]):
            m = d["track_id"] == i
            yield f"track {i}", d["keypoints"][m], d["time_s"][m]
    else:
        yield Path(path).stem, d["keypoints"], d["time_s"] if "time_s" in d.files else np.arange(len(d["keypoints"])) / float(d["fps"])


if __name__ == "__main__":
    lying, down = "--lying-alarm" in sys.argv, "--down-alarm" in sys.argv
    files = [f for f in sys.argv[1:] if f not in ("--lying-alarm", "--down-alarm")]
    win, detector = make_detector([ROOT / w for w in DEPLOY["weights"]], or_rule=ROOT / DEPLOY["or_rule"])
    for f in files:
        for name, kp, t in tracks(f):
            for x in replay(kp, t, win, detector, lying, down)[1]:
                print(f"{name:24} {x['detected_s']:8.1f}s {x['level']:9} {x['label']}" + (f" score {x['score']}" if x.get("score") is not None else ""))

"""On-device adapter around the team's NumPy preprocessing, rule and temporal judge."""
import json
import uuid
from time import perf_counter_ns
from types import SimpleNamespace

import numpy as np

from bytetrack.byte_tracker import BYTETracker
from judge import Alarms, LiveJudge, combine, posture
from skel import to_input
from window_rule import window_features, classify_window


class Track:
    def __init__(self, detector, now):
        self.judge = LiveJudge(detector, 3.0, thr=0.2)
        self.alarms = Alarms()
        self.last_seen = now
        self.incident = None
        self.upright = None
        self.label = "normal"
        self.until = 0
        self.box = None
        self.score = 0.0

    def event(self, label, level, tid, now):
        if self.incident is None:
            self.incident = str(uuid.uuid4())
        return dict(label=label, level=level, track_id=tid, video_s=now,
                    incident_id=self.incident, event_id=str(uuid.uuid4()))

    def step(self, tid, now, points, visible):
        j = self.judge
        before = j.scored
        results = j.add(now, points)
        if j.scored != before:
            self.score = j.detector.model_p
        events = []
        for end, probability, gone in j.suspects:
            e = self.alarms.suspect(end, probability, gone)
            if e and self.label == "normal":
                self.label, self.until = "fall_suspected", now + 3
                events.append(self.event(self.label, e["level"], tid, now))
        j.suspects.clear()
        if now - self.last_seen > 10:
            results.extend(j.close())
        for result in results:
            e = self.alarms.judged(result)
            if e["label"] == "dangerous_fall" and e["level"] == "info":
                continue
            self.label = e["label"]
            self.until = now + 5
            events.append(self.event(self.label, e["level"], tid, now))

        if self.incident and j.pending is None and visible and posture(points[None])[0] == 0:
            if self.upright is None:
                self.upright = now
            if now - self.upright >= 0.5:
                events.append(self.event("incident_closed", "info", tid, now))
                self.incident = self.upright = None
        else:
            self.upright = None
        if now > self.until and j.pending is None and j.down is None:
            self.label = "normal"
        if j.pending is not None and self.label == "normal":
            self.label = "fall_suspected"
        return events


class Pipeline:
    def __init__(self, runner, rule_json):
        rule = json.loads(rule_json)
        # Golden CPU FP32 result for this model bundle. Exercises the Python -> Android
        # tensor bridge before a live person can ever be labelled normal.
        probe = ((np.arange(3264, dtype=np.float32) % 31 - 15) / 16).reshape(3, 64, 17)
        probe[2] = 1
        if abs(runner.probability(probe.astype("<f4").tobytes()) - 0.34290405) > 0.001:
            raise ValueError("분류기 기준 입력 불일치")

        def model(points, sec):
            data = to_input(points, 64, "frame").astype("<f4", copy=False)
            return runner.probability(data.tobytes())

        def by_rule(points, sec):
            f = np.asarray([window_features(points, sec)])
            return classify_window(f, rule["t_tilt"], rule["t_drop"], rule["both"])[0, 1]

        detector = combine([model], by_rule)
        def timed_detector(points, sec):
            begin = perf_counter_ns()
            score = detector(points, sec)
            self.classify_ns += perf_counter_ns() - begin
            self.windows += 1
            timed_detector.model_p = detector.model_p
            return score
        self.detector = timed_detector
        self.classify_ns = self.windows = 0
        self.tracker = BYTETracker(SimpleNamespace(track_thresh=.25, track_buffer=45,
                                                  match_thresh=.8, mot20=False))
        self.tracker.det_thresh = .25
        self.tracks = {}
        self.aliases = {}
        self.last = -1

    def finish(self):
        events = []
        for tid, track in self.tracks.items():
            for result in track.judge.close():
                event = track.alarms.judged(result)
                if event["label"] != "dangerous_fall" or event["level"] != "info":
                    events.append(track.event(event["label"], event["level"], tid, self.last))
        self.tracks.clear()
        self.aliases.clear()
        return json.dumps(events)

    def step(self, raw, width, height, now):
        if now <= self.last:
            raise ValueError("Non-monotonic capture time")
        gap = now - self.last
        self.classify_ns = self.windows = 0
        interrupted = []
        if self.last >= 0 and gap > 3.0:
            interrupted = json.loads(self.finish())
            self.tracker = BYTETracker(self.tracker.args)
            self.tracker.det_thresh = .25
        self.last = now
        rows = np.frombuffer(bytes(raw), dtype="<f4").reshape(-1, 57)
        boxes = rows[:, :5].copy()
        track_start = perf_counter_ns()
        tracked = self.tracker.update(boxes, (height, width), (height, width))
        visible = {}
        reserved = {self.aliases.get(t.track_id, t.track_id) for t in tracked}
        for t in tracked:
            tid = self.aliases.get(t.track_id, t.track_id)
            box = boxes[t.index, :4]
            if tid not in self.tracks:
                # Only relink an unambiguous missing person. Never borrow a visible ID.
                center = (box[:2] + box[2:]) / 2
                candidates = [k for k, p in self.tracks.items() if k not in reserved
                              and now - p.last_seen <= 3 and p.box is not None
                              and np.linalg.norm(center - (p.box[:2] + p.box[2:]) / 2) < p.box[3] - p.box[1]]
                if len(candidates) == 1:
                    tid = self.aliases[t.track_id] = candidates[0]
                    reserved.add(tid)
                else:
                    self.tracks[tid] = Track(self.detector, now)
            self.tracks[tid].box = box
            self.tracks[tid].last_seen = now
            visible[tid] = rows[t.index, 6:].reshape(17, 3)

        tracking_ns = perf_counter_ns() - track_start
        people, events = [], interrupted
        for tid, track in list(self.tracks.items()):
            if gap > .5:
                track.upright = None
            points = visible.get(tid)
            seen = points is not None
            if not seen:
                points = np.zeros((17, 3), np.float32)
            events.extend(track.step(tid, now, points, seen))
            if seen:
                coords = points.copy()
                coords[:, :2] /= [width, height]
                people.append(dict(id=tid, keypoints=coords.tolist(), score=track.score,
                                   state=track.label if track.judge.scored else "preparing"))
            elif now - track.last_seen > 10:
                del self.tracks[tid]
                self.aliases = {k: v for k, v in self.aliases.items() if v != tid}
        return json.dumps(dict(video_s=now, persons=people, events=events,
                               tracking_ns=tracking_ns, classify_ns=self.classify_ns,
                               windows=self.windows), allow_nan=False)

"""Expected 3-class labels for Member A's pack 02 under the team definition, from A's own timing evidence.

  python scripts/judge_expected.py data/A_02 upfall_A09_child data/judge_expected.csv
"""
import csv, sys
from pathlib import Path

a02, train_pack, out = map(Path, sys.argv[1:4])
read = lambda p: list(csv.DictReader(open(p, encoding="utf-8-sig")))
train_subjects = {r["subject"] for r in read(train_pack / "labels.csv") if r["split"] == "train"}
lying = {}                                              # seconds from end of fall to start of rising
for f in ("edf_회복_근거.csv", "le2i_회복_근거.csv"):
    for r in read(a02 / "evidence" / f): lying[r["clip_id"]] = float(r["rise_start_s"]) - float(r["fall_end_s"])
# cases A described in text: lying until the recording ends (>= 5.6 s), or sitting up after about 1.1 s
manual = {"upfrgb_C1S1A1T1": ("dangerous_fall", "lying >= 5.67 s until recording ends"),
          "upfrgb_C2S3A2T1": ("dangerous_fall", "lying >= 6.49 s until recording ends"),
          "upfrgb_C2S5A5T1": ("light_fall", "sat up about 1.1 s after lying"),
          "upfrgb_C2S5A5T3": ("light_fall", "sat up about 1.1 s after lying")}
rows = []
for r in read(a02 / "labels.csv") + read(a02 / "review_only/manifest.csv"):
    c = r["clip_id"]
    if c in manual: exp, why = manual[c]
    elif c in lying: exp, why = ("dangerous_fall" if lying[c] >= 5 else "light_fall"), f"lay {lying[c]:.1f} s before rising"
    elif r["label"] in ("normal", "dangerous_fall"): exp, why = r["label"], "A label"
    else:
        print("no basis, skipped:", c, r["label"]); continue
    rows.append([c, exp, int(r["subject"] in train_subjects), why])
with open(out, "w", newline="") as f:
    w = csv.writer(f); w.writerow(["clip_id", "expected", "in_train_subject", "basis"]); w.writerows(rows)
n = {k: sum(r[1] == k for r in rows) for k in ("normal", "light_fall", "dangerous_fall")}
print(len(rows), n, "| clips of train subjects:", sum(r[2] for r in rows))

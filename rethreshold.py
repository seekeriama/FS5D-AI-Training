"""Recompute the per-type thresholds of a trained model for another target precision, without training again.

Usage: python rethreshold.py <models/date_time folder> [--target-precision 0.98]
Rewrites model.json (thresholds), report.md, the charts and oof_predictions.csv of that folder.
"""
import argparse
import json
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import train  # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument("model_dir")
ap.add_argument("--target-precision", type=float, default=0.98)
ap.add_argument("--data", default=os.path.join(train.ROOT, "data"))
a = ap.parse_args()

mj = os.path.join(a.model_dir, "model.json")
with open(mj, encoding="utf-8") as f:
    meta = json.load(f)
rows, y, prob, classes = train.read_oof(a.model_dir)
with open(os.path.join(a.model_dir, "report.md"), encoding="utf-8") as f:
    header = [f.read().split("\n## Cross-validation")[0].rstrip("\n") + "\n"]
thr, prec, cov = train.write_report(a.model_dir, rows, y, prob, classes, a.target_precision, a.data, header)
meta.pop("threshold", None)
meta.pop("cv_precision_at_threshold", None)
meta.pop("cv_coverage_at_threshold", None)
meta.pop("cv_accuracy_all", None)
meta.update(thresholds={c: round(float(t), 4) for c, t in zip(classes, thr)},
            threshold_note="a prediction is accepted when its probability >= the threshold of the predicted type; > 1 = never",
            target_precision=a.target_precision, cv_precision=prec, cv_coverage=cov)
with open(mj, "w", encoding="utf-8") as f:
    json.dump(meta, f, indent=2, ensure_ascii=False)
print(f"precision {prec * 100:.1f}%, coverage {cov * 100:.1f}%")
for c, t in zip(classes, thr):
    print(f"  {c:<10} {'never' if t > 1 else f'{t:.3f}'}")

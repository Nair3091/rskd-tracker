from pathlib import Path

from evaluate import evaluate
from run_tracker import run

DEFAULT = {"iou_min": 0.3, "max_age": 30, "min_hits": 3}
TRIALS = {"max_age": [60, 90, 120]}
SEQS = ["02", "05"]   # tuning sequences only

for key, values in TRIALS.items():
    for value in values:
        version = f"tune_{key}_{value}"
        for seq in SEQS:
            run(seq, Path("results") / version, **{**DEFAULT, key: value})
        print(f"\n=== {key} = {value} ===")
        evaluate(version, SEQS)
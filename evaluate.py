import sys

import numpy as np

# TrackEval still uses aliases that newer NumPy removed
np.float = float
np.int = int

sys.path.insert(0, "data/TrackEval")
import trackeval


def evaluate(version, seqs):
    names = [f"MOT17-{s}-FRCNN" for s in seqs]
    eval_config = trackeval.Evaluator.get_default_eval_config()
    eval_config.update(
        PRINT_CONFIG=False, PRINT_RESULTS=False, TIME_PROGRESS=False,
        OUTPUT_SUMMARY=False, OUTPUT_DETAILED=False, PLOT_CURVES=False,
        LOG_ON_ERROR=None,
    )
    data_config = trackeval.datasets.MotChallenge2DBox.get_default_dataset_config()
    data_config.update(
        GT_FOLDER="data/MOT17Labels/train", TRACKERS_FOLDER="results",
        TRACKERS_TO_EVAL=[version], TRACKER_SUB_FOLDER="",
        SKIP_SPLIT_FOL=True, SEQ_INFO={n: None for n in names},
        PRINT_CONFIG=False,
    )
    metrics = [
        trackeval.metrics.HOTA(),
        trackeval.metrics.CLEAR({"PRINT_CONFIG": False}),
        trackeval.metrics.Identity({"PRINT_CONFIG": False}),
    ]
    results, _ = trackeval.Evaluator(eval_config).evaluate(
        [trackeval.datasets.MotChallenge2DBox(data_config)], metrics
    )

    print(f"\n{'sequence':<18}{'HOTA':>7}{'IDF1':>7}{'MOTA':>7}{'IDSW':>6}")
    for n in names:
        r = results["MotChallenge2DBox"][version][n]["pedestrian"]
        print(f"{n:<18}{100 * r['HOTA']['HOTA'].mean():>7.2f}"
              f"{100 * r['Identity']['IDF1']:>7.2f}"
              f"{100 * r['CLEAR']['MOTA']:>7.2f}"
              f"{int(r['CLEAR']['IDSW']):>6}")


if __name__ == "__main__":
    evaluate(sys.argv[1], sys.argv[2:])
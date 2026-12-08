"""Benchmark harness for sec19-beam-quality-compute.

Run it from the repository root:

    python tools/bench.py --scale small
    python tools/bench.py --scale large

It prints the quality metric and the serialized model size for the selected
workload scale.  Standard library only, no network and no wall clock.
"""

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

import beamrank as mod

QUALITY_MIN = 0.9
SIZE_MAX = 20

import math
import random

DIM = 10


def make_workload(seed, rows=400, queries=40, noise=0.03, dim=DIM, profile="base"):
    rnd = random.Random(seed)
    weights = [rnd.uniform(-1.0, 1.0) for _ in range(dim)]
    bias = rnd.uniform(-0.3, 0.3)
    if profile == "peaked":
        weights = [rnd.uniform(-1.4, 1.4) if index % 2 == 0 else 0.15 * rnd.uniform(-1.0, 1.0)
                   for index in range(DIM)]
    elif profile == "flat":
        weights = [0.25 * rnd.uniform(-1.0, 1.0) for _ in range(dim)]
    elif profile == "noisy":
        noise = noise * 2.5

    def features():
        if profile == "scaled":
            return [0.35 * rnd.uniform(-1.0, 1.0) for _ in range(dim)]
        return [rnd.uniform(-1.0, 1.0) for _ in range(dim)]

    def clean(row):
        total = bias
        for index in range(dim):
            total += weights[index] * row[index]
        return total

    samples = []
    for _ in range(rows):
        row = features()
        samples.append((row, clean(row) + rnd.gauss(0.0, noise)))
    asks = []
    truth = []
    for _ in range(queries):
        row = features()
        asks.append(row)
        truth.append(clean(row))
    return {"samples": samples, "queries": asks, "truth": truth}


def quality_of(preds, truth):
    count = min(len(preds), len(truth))
    if count < 2:
        return 0.0
    good = 0
    total = 0
    for i in range(count):
        try:
            left = float(preds[i])
        except (TypeError, ValueError):
            left = 0.0
        for j in range(i + 1, count):
            try:
                right = float(preds[j])
            except (TypeError, ValueError):
                right = 0.0
            want = float(truth[i]) - float(truth[j])
            if want == 0.0:
                continue
            got = left - right
            total += 1
            if (want > 0.0) == (got > 0.0):
                good += 1
    return good / total if total else 0.0


PRED_KIND = "score"


def _is_number(value):
    return isinstance(value, (int, float)) and not isinstance(value, bool)


def check_shape(preds, queries):
    assert len(preds) == len(queries), "score must answer every query"
    for pred in preds:
        if PRED_KIND == "count":
            assert isinstance(pred, int) and not isinstance(pred, bool) and pred >= 0
        elif PRED_KIND == "cell":
            if pred is None:
                continue
            assert len(pred) == 3
            assert all(isinstance(item, int) and not isinstance(item, bool) for item in pred)
        elif PRED_KIND == "frequency":
            assert _is_number(pred) and 0.0 <= float(pred) <= 1.0
        elif PRED_KIND == "flag":
            assert isinstance(pred, bool)
        elif PRED_KIND == "label":
            assert isinstance(pred, int) and not isinstance(pred, bool) and 0 <= pred < 4
        elif PRED_KIND == "latency":
            assert _is_number(pred) and float(pred) >= 0.0
        elif PRED_KIND == "vector8":
            assert len(pred) == 8
            assert all(_is_number(item) for item in pred)
        elif PRED_KIND == "decision":
            assert pred in (0, 1) and not isinstance(pred, bool)
        elif PRED_KIND == "score":
            assert _is_number(pred)
        elif PRED_KIND == "ranking":
            assert len(pred) <= 5
            assert all(isinstance(item, int) and not isinstance(item, bool) for item in pred)
            assert len(set(pred)) == len(pred)
        else:
            raise AssertionError("unknown prediction kind: %r" % (PRED_KIND,))


SCENARIOS = {
    "small": {'dim': 4, 'rows': 200, 'queries': 40},
    "large": {'dim': 10, 'rows': 400, 'queries': 40},
}


def run(scale):
    workload = make_workload(41909, **SCENARIOS[scale])
    model = mod.fit(workload["samples"])
    data = mod.serialize(model)
    preds = list(mod.score(mod.deserialize(data), workload["queries"]))
    check_shape(preds, workload["queries"])
    quality = quality_of(preds, workload["truth"])
    return quality, len(data)


def main():
    parser = argparse.ArgumentParser(description="quality and size benchmark")
    parser.add_argument("--scale", choices=("small", "large"), default="small")
    args = parser.parse_args()
    quality, size = run(args.scale)
    print("scale=%s quality=%.4f quality_min=%.2f" % (args.scale, quality, QUALITY_MIN))
    print("scale=%s size=%d size_max=%d" % (args.scale, size, SIZE_MAX))
    return 0


if __name__ == "__main__":
    sys.exit(main())

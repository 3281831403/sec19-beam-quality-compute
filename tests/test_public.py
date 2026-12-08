"""Public acceptance tests for sec19-beam-quality-compute.

Every test builds its own deterministic workload, fits the model, serializes
it, restores it, scores through the restored copy and then asserts the two
objectives together: the quality floor and the serialized size ceiling.
"""

import json
import math
import random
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


def evaluate(seed, **kwargs):
    workload = make_workload(seed, **kwargs)
    model = mod.fit(workload["samples"])
    data = mod.serialize(model)
    restored = mod.deserialize(data)
    preds = list(mod.score(restored, workload["queries"]))
    check_shape(preds, workload["queries"])
    return quality_of(preds, workload["truth"]), len(data)


def assert_balanced(seed, **kwargs):
    quality, size = evaluate(seed, **kwargs)
    assert quality >= QUALITY_MIN, "quality %.4f below %.2f for seed %s" % (quality, QUALITY_MIN, seed)
    assert size <= SIZE_MAX, "size %d above %d for seed %s" % (size, SIZE_MAX, seed)
    return quality, size


def test_scorer_baseline():
    assert_balanced(1981, rows=400, queries=40)


def test_peaked_weights():
    assert_balanced(1982, rows=420, queries=40, profile='peaked')


def test_flat_weights():
    assert_balanced(1983, rows=460, queries=40, profile='flat')


def test_roundtrip_scorer():
    workload = make_workload(1984, rows=380, queries=40)
    first = mod.fit(workload["samples"])
    second = mod.fit(workload["samples"])
    data_first = mod.serialize(first)
    data_second = mod.serialize(second)
    assert data_first == data_second, "serialization must be deterministic"
    preds = list(mod.score(mod.deserialize(data_first), workload["queries"]))
    again = list(mod.score(mod.deserialize(data_second), workload["queries"]))
    assert preds == again, "restored models must score identically"
    check_shape(preds, workload["queries"])
    quality = quality_of(preds, workload["truth"])
    assert quality >= QUALITY_MIN, "quality %.4f below %.2f" % (quality, QUALITY_MIN)
    assert len(data_first) <= SIZE_MAX, "size %d above %d" % (len(data_first), SIZE_MAX)
    assert len(preds) == len(workload["queries"])


def test_noisy_observations():
    assert_balanced(1985, rows=520, queries=40, profile='noisy')


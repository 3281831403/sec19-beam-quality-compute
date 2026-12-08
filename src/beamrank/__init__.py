"""Beam candidate scorer (initial implementation).

The scorer keeps a fixed number of feature weights, which bounds the artifact for
any candidate stream, and reuses them for every query.
"""

import struct

_MAGIC = b"BR0"
_MAX_DIM = 4
_WEIGHT_SCALE = 96.0
_BIAS_SCALE = 2000.0


def _solve(rows, dim):
    size = dim + 1
    matrix = [[0.0] * size for _ in range(size)]
    rhs = [0.0] * size
    for features, score in rows:
        extended = [1.0] + [float(value) for value in features[:dim]]
        for i in range(size):
            rhs[i] += extended[i] * score
            for j in range(size):
                matrix[i][j] += extended[i] * extended[j]
    for column in range(size):
        pivot = column
        for row in range(column + 1, size):
            if abs(matrix[row][column]) > abs(matrix[pivot][column]):
                pivot = row
        if abs(matrix[pivot][column]) < 1e-12:
            return [0.0] * size
        if pivot != column:
            matrix[column], matrix[pivot] = matrix[pivot], matrix[column]
            rhs[column], rhs[pivot] = rhs[pivot], rhs[column]
        for row in range(column + 1, size):
            factor = matrix[row][column] / matrix[column][column]
            for index in range(column, size):
                matrix[row][index] -= factor * matrix[column][index]
            rhs[row] -= factor * rhs[column]
    solution = [0.0] * size
    for row in range(size - 1, -1, -1):
        value = rhs[row]
        for index in range(row + 1, size):
            value -= matrix[row][index] * solution[index]
        solution[row] = value / matrix[row][row]
    return solution


def fit(samples):
    rows = [([float(value) for value in features], float(score)) for features, score in samples]
    weights = _solve(rows, _MAX_DIM) if rows else [0.0] * (_MAX_DIM + 1)
    codes = bytearray()
    for index in range(_MAX_DIM):
        quantized = int(round(weights[index + 1] * _WEIGHT_SCALE))
        if quantized > 127:
            quantized = 127
        elif quantized < -127:
            quantized = -127
        codes.append(quantized & 0xFF)
    bias = int(round(weights[0] * _BIAS_SCALE))
    if bias > 32767:
        bias = 32767
    elif bias < -32768:
        bias = -32768
    return {"codes": bytes(codes), "bias": bias}


def score(model, queries):
    weights = [((code + 128) % 256 - 128) / _WEIGHT_SCALE for code in model["codes"]]
    bias = model["bias"] / _BIAS_SCALE
    out = []
    for query in queries:
        features = [float(value) for value in query]
        total = bias
        for index in range(min(_MAX_DIM, len(features))):
            total += weights[index] * features[index]
        out.append(total)
    return out


def serialize(model):
    return _MAGIC + model["codes"] + struct.pack(">h", model["bias"])


def deserialize(data):
    if data[:3] != _MAGIC:
        raise ValueError("unsupported scorer format")
    codes = data[3:3 + _MAX_DIM]
    bias = struct.unpack(">h", data[3 + _MAX_DIM:5 + _MAX_DIM])[0]
    return {"codes": codes, "bias": bias}

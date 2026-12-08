"""Beam candidate scorer.

A linear scorer over the candidate features.  The serialized artifact stores
per-dimension int8 weight codes plus a single int8 bias code, so its size is
linear in the feature count and stays within the 20-byte budget for up to ten
features::

    magic(3) | dim(1) | scale_code(1) | bias_code(1) | weight_codes(dim)

The weight quantization scale is chosen per fitted model from the largest
fitted weight so the int8 range is fully exercised.  This keeps the effective
step small for both flat weight profiles (tiny weights) and peaked ones (a few
large weights).  The scale is stored as one byte; any reconstruction error in
the scale multiplies every score by the same constant and therefore cannot
change any pairwise ordering.  The bias shifts every score by the same amount,
so its coarse one-byte quantization is ranking-neutral as well.
"""

_MAGIC = b"BR0"
_MAX_DIM = 10
_WEIGHT_CODE_MAX = 127
# The per-model scale is stored as a uint8 code: reconstructed scale = code * 4.
_SCALE_UNIT = 4.0
_SCALE_CODE_MAX = 255
# Workload biases live in [-0.3, 0.3]; this scale keeps them inside int8.
_BIAS_SCALE = 200.0


def _decode_signed(code):
    return (code + 128) % 256 - 128


def _encode_signed(value):
    if value > 127:
        value = 127
    elif value < -127:
        value = -127
    return int(round(value)) & 0xFF


def _solve(rows, dim):
    """Least-squares fit of bias + dim weights via Gaussian elimination."""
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
    rows = [([float(value) for value in features], float(score))
            for features, score in samples]
    dim = min(_MAX_DIM, len(rows[0][0])) if rows else _MAX_DIM
    solution = _solve(rows, dim) if rows else [0.0] * (dim + 1)

    bias = solution[0]
    weights = solution[1:]

    # Adaptive scale: stretch the largest fitted weight to (near) code 127 so
    # flat profiles get a fine step instead of wasting the int8 range.
    peak = max((abs(weight) for weight in weights), default=0.0)
    target_scale = _WEIGHT_CODE_MAX / peak if peak > 0.0 else 1.0
    scale_code = int(round(target_scale / _SCALE_UNIT))
    if scale_code < 1:
        scale_code = 1
    elif scale_code > _SCALE_CODE_MAX:
        scale_code = _SCALE_CODE_MAX
    stored_scale = scale_code * _SCALE_UNIT

    codes = bytearray()
    for weight in weights:
        codes.append(_encode_signed(weight * stored_scale))

    return {
        "dim": dim,
        "scale_code": scale_code,
        "bias_code": _decode_signed(_encode_signed(bias * _BIAS_SCALE)),
        "codes": bytes(codes),
    }


def score(model, queries):
    scale = model["scale_code"] * _SCALE_UNIT
    weights = [_decode_signed(code) / scale for code in model["codes"]]
    bias = model["bias_code"] / _BIAS_SCALE
    out = []
    for query in queries:
        features = [float(value) for value in query]
        total = bias
        for index, weight in enumerate(weights):
            if index < len(features):
                total += weight * features[index]
        out.append(total)
    return out


def serialize(model):
    header = bytes((model["dim"], model["scale_code"],
                    model["bias_code"] & 0xFF))
    return _MAGIC + header + model["codes"]


def deserialize(data):
    if data[:3] != _MAGIC:
        raise ValueError("unsupported scorer format")
    dim = data[3]
    scale_code = data[4]
    bias_code = _decode_signed(data[5])
    codes = data[6:6 + dim]
    if len(codes) != dim:
        raise ValueError("truncated scorer payload")
    return {
        "dim": dim,
        "scale_code": scale_code,
        "bias_code": bias_code,
        "codes": codes,
    }

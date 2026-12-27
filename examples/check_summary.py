"""Check the real-arithmetic merge used for interval mass on a CPU.

This small NumPy model isolates the algebra from kernel rounding. For a
target execution that checks every output, run docs/trace_attention.py.
"""
from typing import NamedTuple
import numpy as np


class Summary(NamedTuple):
    peak: float
    mass: float
    selected: float


EMPTY = Summary(0.0, 0.0, 0.0)


def summarize(scores, positions, lo, hi):
    if len(scores) == 0:
        return EMPTY
    peak = scores.max()
    weights = np.exp2(scores - peak)
    return Summary(peak, weights.sum(), weights[(lo <= positions) & (positions < hi)].sum())


def merge(a, b):
    if a.mass == 0:
        return b
    if b.mass == 0:
        return a
    peak = max(a.peak, b.peak)
    left, right = np.exp2(a.peak - peak), np.exp2(b.peak - peak)
    return Summary(peak, left*a.mass + right*b.mass,
                   left*a.selected + right*b.selected)


def check(scores, lo, hi):
    positions = np.arange(len(scores))
    whole = summarize(scores, positions, lo, hi)
    for split in range(len(scores) + 1):
        a = summarize(scores[:split], positions[:split], lo, hi)
        b = summarize(scores[split:], positions[split:], lo, hi)
        np.testing.assert_allclose(merge(a, b), whole, rtol=2e-14, atol=1e-14)
    return whole.selected / whole.mass if whole.mass else 0.0


def main():
    mass = check(np.zeros(257), 47, 138)
    np.testing.assert_allclose(mass, 91 / 257)
    print(f"Uniform row, [47, 138)    {mass:.9f} = 91/257")
    check(np.array([]), 0, 1)
    check(np.array([-4., 3., 9., -2., 12.]), 1, 4)
    # For unequal peaks an unscaled numerator gives a different answer.
    single = check(np.array([0., 2.]), 0, 1)
    np.testing.assert_allclose(single, 0.2)
    print(f"Two peaks, [0, 1)        {single:.9f} (omitting rescaling gives 0.8)")
    # Composition of affine functions is associative but order-sensitive.
    def then(a, b):
        return b[0]*a[0], b[0]*a[1] + b[1]
    a, b, c = (2, 0), (1, 1), (3, 0)
    assert then(then(a, b), c) == then(a, then(b, c))
    assert then(a, b) != then(b, a)
    print("Double then increment    2x + 1")
    print("Increment then double    2x + 2")


if __name__ == "__main__":
    main()

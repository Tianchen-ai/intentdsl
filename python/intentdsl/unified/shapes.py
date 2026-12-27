"""Shape proofs shared by the language frontend and offline authoring tools."""

import math
from typing import NamedTuple


def reduction_axes(rank, axes):
    """Normalize an explicit nonempty tuple of axes against the original rank."""
    if not axes or any(type(x) is not int for x in axes):
        raise ValueError("expected an integer axis or nonempty tuple of axes")
    dims = tuple(x + rank if x < 0 else x for x in axes)
    if len(set(dims)) != len(dims) or any(x < 0 or x >= rank for x in dims):
        raise ValueError("reduction axes must be distinct and in range")
    return dims


def check_reshape(source, target):
    if any(isinstance(n, int) and n < 0 for n in target):
        raise ValueError("reshape requires nonnegative extents")
    if all(isinstance(n, int) for n in (*source, *target)):
        if math.prod(source) != math.prod(target):
            raise ValueError(f"reshape must preserve the element count: {source} to {target}")


def window_shape(source, sizes, axes=None, stride=None, padding=None, dilation=None):
    """Return the position and tap shape, normalized axes and sampling geometry."""
    rank = len(source)
    if not isinstance(sizes, tuple) or not 1 <= len(sizes) <= rank:
        raise ValueError("unfold sizes must be a nonempty tuple within the input rank")
    count = len(sizes)

    def sequence(node, default, low):
        v = node if node is not None else default
        if type(v) is int:
            v = (v,) * count
        if (not isinstance(v, tuple) or len(v) != count
                or any(type(i) is not int or i < low for i in v)):
            raise ValueError("invalid unfold dimension or step")
        return v

    sizes = sequence(None, sizes, 1)
    axes = sequence(axes, tuple(range(rank - count, rank)), -rank)
    axes = tuple(d + rank if d < 0 else d for d in axes)
    if len(set(axes)) != count or any(d >= rank for d in axes):
        raise ValueError("unfold axes must be distinct input dimensions")
    steps = sequence(stride, 1, 1)
    pads = sequence(padding, 0, 0)
    gaps = sequence(dilation, 1, 1)
    shape = list(source) + list(sizes)
    for d, w, s, p, g in zip(axes, sizes, steps, pads, gaps):
        if type(shape[d]) is int:
            shape[d] = (shape[d] + 2*p - g*(w-1) - 1) // s + 1
            if shape[d] <= 0:
                raise ValueError("unfold has no complete positions")
    return tuple(shape), axes, steps, pads, gaps


class Contraction(NamedTuple):
    left: tuple
    right: tuple
    left_batch: tuple
    right_batch: tuple
    permutation: tuple
    shape: tuple


def named_contraction(spec, left, right):
    """Parse an explicit binary contraction without executing author code."""
    if not isinstance(spec, str):
        raise ValueError("einsum requires a static equation")
    inputs, arrow, out = "".join(spec.split()).partition("->")
    lhs, comma, rhs = inputs.partition(",")
    if not (arrow and comma and lhs and rhs and (lhs + rhs + out).isascii()
            and (lhs + rhs + out).isalpha()):
        raise ValueError("einsum requires two operands and an explicit -> output")
    if any(len(set(s)) != len(s) for s in (lhs, rhs, out)):
        raise ValueError("einsum requires distinct labels within each term")
    if not set(out) <= set(lhs + rhs) or not (set(lhs) ^ set(rhs)) <= set(out):
        raise ValueError("einsum can reduce only shared labels and cannot create axes")
    reduced = [i for i in lhs if i not in out]
    if not reduced:
        raise ValueError("einsum requires at least one contraction label")
    if (len(lhs), len(rhs)) != (len(left), len(right)):
        raise ValueError("einsum requires one label for each input axis")
    for label in lhs:
        if label in rhs:
            d, e = left[lhs.index(label)], right[rhs.index(label)]
            if isinstance(d, int) and isinstance(e, int) and d != e:
                raise ValueError(f"einsum label {label} has conflicting extents {d} and {e}")
    grouped = [i for i in lhs if i in rhs and i in out]
    natural = grouped + [i for i in lhs if i not in rhs] + [i for i in rhs if i not in lhs]

    def positions(term, labels):
        return tuple(term.index(i) for i in labels)

    a, b = positions(lhs, reduced), positions(rhs, reduced)
    x, y = positions(lhs, grouped), positions(rhs, grouped)
    dims = dict(zip(lhs + rhs, (*left, *right)))
    return Contraction(a, b, x, y, positions(natural, out), tuple(dims[i] for i in out))

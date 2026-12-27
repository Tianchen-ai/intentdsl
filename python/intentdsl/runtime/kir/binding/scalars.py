"""Round Python scalars to the declared KIR format before native transport."""

import math
import operator
import struct


def half_bits(x):
    try:
        return struct.unpack("=H", struct.pack("=e", x))[0]
    except OverflowError:
        return 0xfc00 if x < 0 else 0x7c00


def bfloat_bits(x):
    # Round the Python scalar once. Passing through float32 first would
    # lose which side of a bfloat16 midpoint the caller supplied.
    sign = 0x8000 if math.copysign(1., x) < 0 else 0
    if math.isnan(x):
        return sign | 0x7fc0
    magnitude = abs(x)
    if magnitude < 2. ** -126:
        return sign | round(math.ldexp(magnitude, 133))
    if magnitude >= 2. ** 128:
        return sign | 0x7f80
    mantissa, exponent = math.frexp(magnitude)
    # frexp returns 0.5 <= mantissa < 1. Add the rounded significand
    # including its leading bit, allowing a carry into the exponent.
    payload = ((exponent + 125) << 7) + round(mantissa * 256)
    return sign | payload


def program_scalar(dtype, value):
    """Round a host number once before it crosses a program call boundary."""
    if dtype == "f64":
        return float(value)
    if dtype == "f32":
        try:
            return struct.unpack("=f", struct.pack("=f", float(value)))[0]
        except OverflowError:
            return -math.inf if value < 0 else math.inf
    if dtype == "f16":
        return struct.unpack("=e", struct.pack("=H", half_bits(float(value))))[0]
    if dtype == "bf16":
        bits = bfloat_bits(float(value)) << 16
        return struct.unpack("=f", struct.pack("=I", bits))[0]
    if dtype == "i1":
        return bool(value)
    number = operator.index(value)
    signed = not dtype.startswith("ui")
    width = 64 if dtype == "index" else int(dtype.lstrip("ui"))
    limit = 1 << (width - int(signed))
    if not -(limit if signed else 0) <= number < limit:
        raise ValueError(f"host integer is out of range for {dtype}")
    return number

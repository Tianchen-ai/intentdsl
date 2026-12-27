"""CUDA Python launchers receive narrow floating arguments widened to binary32."""
import struct

from intentdsl.runtime.kir.binding.scalars import bfloat_bits, half_bits


def _half(value):
    return struct.unpack("=e", struct.pack("=H", half_bits(value)))[0]


def _bfloat(value):
    return struct.unpack("=f", struct.pack("=I", bfloat_bits(value) << 16))[0]


def narrow_slots(abi):
    # Round the original Python number before the SDK can narrow it to fp32.
    # Device entry then restores the declared arithmetic type exactly.
    encoders = {"f16": _half, "bf16": _bfloat}
    return tuple((i, encoders[arg["dtype"]]) for i, arg in enumerate(abi)
                 if arg["direction"] == "Scalar" and arg["dtype"] in encoders)


def bind_narrow(values, slots):
    if not slots:
        return values
    packed = list(values)
    for i, convert in slots:
        packed[i] = convert(values[i])
    return tuple(packed)

# The split-square tail follows the approach in fdlibm.
# https://github.com/JuliaMath/openlibm/blob/master/src/e_asinf.c
# https://github.com/JuliaMath/openlibm/blob/master/src/s_erff.c
# https://github.com/JuliaMath/openlibm/blob/master/src/s_erf.c
# https://github.com/JuliaMath/openlibm/blob/master/src/e_lgammaf_r.c
# Float conversion by Ian Lance Taylor, Cygnus Support.
# Copyright (C) 1993 by Sun Microsystems, Inc. All rights reserved.
# Developed at SunPro, a Sun Microsystems, Inc. business.
# Permission to use, copy, modify, and distribute this software is freely
# granted, provided that this notice is preserved.
@ct.function
def _erf_correction(z):
    # Chebyshev interpolation of erf(sqrt(z))/sqrt(z) - 1 for 0 <= z <= 1.
    p = 7.8758748714e-05 * z - 8.0168643035e-04
    p = p * z + 5.1890872419e-03
    p = p * z - 2.6854211465e-02
    p = p * z + 1.1283594370e-01
    p = p * z - 3.7612625957e-01
    p = p * z + 1.2837916613e-01
    return p


@ct.function
def tile_erf(x):
    # Independent lanes, including mixed-sign tiles and non-finite values.
    wide = ct.astype(x, ct.float32)
    u = ct.abs(wide)
    z = wide * wide
    p = _erf_correction(z)
    small = wide + wide * p
    # Interpolate exp(u*u)*erfc(u) for u in [1, 4], shifted by two.
    y = u - 2.0
    q = -4.1231427872e-07 * y + 3.9375654524e-06
    q = q * y - 1.7853137251e-05
    q = q * y + 5.8910172811e-05
    q = q * y - 1.8484925386e-04
    q = q * y + 5.8928184444e-04
    q = q * y - 1.8305415288e-03
    q = q * y + 5.4419697262e-03
    q = q * y - 1.5461135656e-02
    q = q * y + 4.1802581400e-02
    q = q * y - 1.0679641366e-01
    q = q * y + 2.5539568067e-01
    big = 1.0 - q * ct.exp(-z)
    # erf(4) rounds to 1 in binary32. Saturate even if y overflows.
    big = ct.where(u >= 4.0, 1.0, big)
    value = ct.where(u <= 1.0, small, ct.where(wide < 0.0, -big, big))
    return ct.astype(value, x.dtype)


@ct.function
def tile_erfc(x):
    wide = ct.astype(x, ct.float32)
    u = ct.abs(wide)
    z = wide * wide
    p = _erf_correction(z)
    # Group the subtraction to avoid first rounding erf to one.
    small = (1.0 - wide) - wide * p
    # For 1 <= u <= 11 interpolate u * erfcx(u) in 1/u - 1/2.
    # The high part has an exact square. Preserve the residual and
    # the final subnormal result instead of subtracting the rounded erf.
    t = ct.minimum(ct.maximum(u, 1.0), 11.0)
    r = 1.0 / t
    y = r - 0.5
    q = 1.2404216068e-01 * y - 1.1884593581e-01
    q = q * y - 5.5894811439e-02
    q = q * y + 1.4282943012e-01
    q = q * y - 1.1060800949e-01
    q = q * y + 3.8898496170e-02
    q = q * y + 4.3012572769e-02
    q = q * y - 1.0868976360e-01
    q = q * y + 1.1894594655e-01
    q = q * y - 3.6634194021e-02
    q = q * y - 1.6721086174e-01
    q = q * y + 5.1079135481e-01
    high = ct.bitcast(ct.bitcast(t, ct.uint32) & 0xFFFFE000, ct.float32)
    # Keep both exponential factors normal. Only the final product may
    # underflow, so the smallest surviving coefficient is rounded once.
    half = ct.exp(-0.5 * high * high)
    residual = ct.exp((high - t) * (high + t))
    tail = ((r * q) * residual * half) * half
    big = ct.where(wide < 0.0, 2.0 - tail, tail)
    value = ct.where(u < 1.0, small, big)
    return ct.astype(ct.where(ct.isnan(wide), wide, value), x.dtype)

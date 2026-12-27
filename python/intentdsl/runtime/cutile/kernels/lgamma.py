# Original range reduction derived from fdlibm.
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
def _lgamma_positive(x):
    # Chebyshev interpolation on [3/4, 5/2]. For smaller arguments
    # use the identity Gamma(1+x) = x Gamma(x). Factor
    # out both zeros to retain relative accuracy near one and two.
    shift = x < 0.75
    t = ct.where(shift, x, x - 1.0)
    y = t - 0.5
    q = -1.6174992529e-04 * y + 5.4184587691e-04
    q = q * y - 6.6539998054e-04
    q = q * y + 5.3966929122e-04
    q = q * y - 9.4005592352e-04
    q = q * y + 1.9591332005e-03
    q = q * y - 3.3015909899e-03
    q = q * y + 5.4476622270e-03
    q = q * y - 9.4091149696e-03
    q = q * y + 1.6795963728e-02
    q = q * y - 3.1309771655e-02
    q = q * y + 6.2911486250e-02
    q = q * y - 1.4595986741e-01
    q = q * y + 4.8312894973e-01
    logarithm = ct.log(x)
    near = (q * t) * (t - 1.0) - ct.where(shift, logarithm, 0.0)
    # Approximate x times the Stirling correction on 0 <= 1/x^2 <= 0.16.
    inv = 1.0 / ct.maximum(x, 2.5)
    z = inv * inv
    p = 4.2251678714e-04 * z - 5.4770855465e-04
    p = p * z + 7.9117516776e-04
    p = p * z - 2.7777302679e-03
    p = p * z + 8.3333333183e-02
    large = (x - 0.5) * (logarithm - 1.0) + (0.41893853320467274 + p * inv)
    return ct.where(x < 2.5, near, large)


@ct.function
def tile_lgamma(x):
    a = ct.astype(x, ct.float32)
    u = ct.abs(a)
    pos = _lgamma_positive(u)
    # Reflect around the nearest integer to keep the angle small.
    d = a - ct.floor(a + 0.5)
    sine = ct.abs(ct.sin(d * 3.141592653589793))
    neg = (1.1447298858494002 - ct.log(sine * u)) - pos
    value = ct.where((a < 0.0) & (u >= 2.0 ** -21), neg, pos)
    pole = (a <= 0.0) & (a == ct.floor(a))
    value = ct.where(pole | (u == float("inf")), float("inf"), value)
    value = ct.where((a == 1.0) | (a == 2.0), 0.0, value)
    value = ct.where(ct.isnan(a), a, value)
    return ct.astype(value, x.dtype)

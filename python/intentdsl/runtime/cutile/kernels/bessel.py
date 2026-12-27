# The large-argument branch uses the Cephes expansion attributed below.
@ct.function
def _chebyshev(x, coefficients: ct.Constant):
    current = ct.full(x.shape, coefficients[0], dtype=x.dtype)
    previous = ct.full(x.shape, 0.0, dtype=x.dtype)
    second_previous = previous
    for coefficient in ct.static_iter(coefficients[1:]):
        second_previous = previous
        previous = current
        current = x * previous - second_previous + coefficient
    return 0.5 * (current - second_previous)


@ct.function
def tile_i0(x):
    # I0(x) = sum_k (x*x/4)^k / (k!)^2. On |x| <= 8 all terms are
    # nonnegative and the relative tail after degree 15 is below 2e-10.
    ax = ct.abs(ct.astype(x, ct.float32))
    z = (ax * ax) * 0.25
    p = 5.8479111860e-25 * z + 1.3157801051e-22
    p = p * z + 2.5789289454e-20
    p = p * z + 4.3583898321e-18
    p = p * z + 6.2760810936e-16
    p = p * z + 7.5940583032e-14
    p = p * z + 7.5940581948e-12
    p = p * z + 6.1511873373e-10
    p = p * z + 3.9367598959e-08
    p = p * z + 1.9290123419e-06
    p = p * z + 6.9444446126e-05
    p = p * z + 1.7361111240e-03
    p = p * z + 2.7777777985e-02
    p = p * z + 2.5000000000e-01
    p = p * z + 1.0000000000e+00
    p = p * z + 1.0000000000e+00
    value = p
    if ct.max(ct.astype(ax > 8.0, ct.int32)) != 0:
        # Cephes expansion also used by ATen's CUDA i0:
        # https://github.com/pytorch/pytorch/blob/main/aten/src/ATen/native/cuda/Math.cuh
        # Keep f64 through scaling: exp can overflow while I0 is finite.
        magnitude = ct.astype(ax, ct.float64)
        large_x = ct.maximum(magnitude, 8.0)
        large = ct.exp(large_x) * _chebyshev(32.0 / large_x - 2.0, (
            -1.79417853150680611778e-12,
            -1.32158118404477131188e-11, -3.14991652796324136454e-11,
            1.18891471078464383424e-11, 4.94060238822496958910e-10,
            3.39623202570838634515e-09, 2.26666899049817806459e-08,
            2.04891858946906374183e-07, 2.89137052083475648297e-06,
            6.88975834691682398426e-05, 3.36911647825569408990e-03,
            8.04490411014108831608e-01,
        )) / ct.sqrt(large_x)
        value = ct.where(ax <= 8.0, p, ct.astype(large, ct.float32))
    value = ct.where(ax == float("inf"), float("inf"), value)
    value = ct.where(ct.isnan(ax), ax, value)
    return ct.astype(value, x.dtype)

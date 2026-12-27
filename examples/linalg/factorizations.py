"""In-place factorizations with one independent owner per matrix."""
import intentdsl as I


@I.kernel
def cholesky_right_looking(a: I.InOut[I.f32, ("B", "N", "N")]):
    for b in I.parallel(a.dim(0)):
        for k in I.ordered(a.dim(1)):
            diag = I.sqrt(a[b, k, k])
            a[b, k, k] = diag
            for i in I.ordered(k + 1, a.dim(1)):
                a[b, i, k] = a[b, i, k] / diag
                a[b, k, i] = I.f32(0)
            for i in I.ordered(k + 1, a.dim(1)):
                for j in I.ordered(k + 1, i + 1):
                    a[b, i, j] = a[b, i, j] - a[b, i, k] * a[b, j, k]


@I.kernel
def householder_qr(a: I.InOut[I.f32, ("B", "M", "N")], tau: I.Out[I.f32, ("B", "N")]):
    """Store R and the compact reflectors in the same array as the input."""
    I.require(a.dim(1) >= a.dim(2))
    for b in I.parallel(a.dim(0)):
        for k in I.ordered(a.dim(2)):
            tail = I.f32(0)
            for i in I.ordered(k + 1, a.dim(1)):
                tail = tail + a[b, i, k] * a[b, i, k]
            alpha = a[b, k, k]
            norm = I.sqrt(alpha * alpha + tail)
            beta = I.select(alpha >= 0.0, -norm, norm)
            t = I.f32(0)
            if tail > 0.0:
                t = (beta - alpha) / beta
                a[b, k, k] = beta
                for i in I.ordered(k + 1, a.dim(1)):
                    a[b, i, k] = a[b, i, k] / (alpha - beta)
            tau[b, k] = t
            for j in I.ordered(k + 1, a.dim(2)):
                dot = a[b, k, j]
                for i in I.ordered(k + 1, a.dim(1)):
                    dot = dot + a[b, i, k] * a[b, i, j]
                correction = t * dot
                a[b, k, j] = a[b, k, j] - correction
                for i in I.ordered(k + 1, a.dim(1)):
                    a[b, i, j] = a[b, i, j] - correction * a[b, i, k]

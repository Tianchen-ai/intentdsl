"""Contractions over logical windows and matrix products with reduced output."""
import intentdsl as I


@I.kernel
def filter_bank(
    signal: I.In[I.f32, ("B", "C", "T")],
    filters: I.In[I.f32, ("F", "C", 5)],
    result: I.Out[I.f32, ("B", "F", "T")],
):
    """Cross-correlate each signal with a bank of five-tap filters."""
    windows = I.unfold(signal, (5,), padding=2)
    result[:, :, :] = I.einsum("bctk,fck->bft", windows, filters, acc=I.f32)


@I.kernel
def image_features(
    x: I.In[I.f32, ("B", "C", "H", "W")],
    weights: I.In[I.f32, ("F", "C", 3, 3)],
    bias: I.In[I.f32, ("F",)],
    result: I.Out[I.f32, ("B", "F", "H", "W")],
):
    """Apply a bank of zero-padded 3 by 3 filters and a channel bias."""
    patches = I.unfold(x, (3, 3), padding=1)
    features = I.einsum("bchwij,fcij->bfhw", patches, weights, acc=I.f32)
    result[:, :, :, :] = features + bias[None, :, None, None]


@I.kernel
def gram_residual(
    x: I.In[I.f32, ("M", "K")],
    target: I.In[I.f32, ("M", "M")],
    error: I.Out[I.f32, (1,)],
):
    """Sum absolute errors against a possibly asymmetric similarity target."""
    score = I.matmul(x, x, transpose_rhs=True, acc=I.f32)
    error[0] = I.sum(I.abs(score - target[:, :]), axis=(0, 1), acc=I.f32)


@I.kernel
def cross_residual(
    x: I.In[I.f32, ("M", "K")],
    y: I.In[I.f32, ("N", "K")],
    target: I.In[I.f32, ("M", "N")],
    error: I.Out[I.f32, (1,)],
):
    """Compare two independently supplied feature sets."""
    score = I.matmul(x, y, transpose_rhs=True, acc=I.f32)
    error[0] = I.sum(I.abs(score - target[:, :]), axis=(0, 1), acc=I.f32)


@I.kernel
def row_energy(
    x: I.In[I.f32, ("M", "K")],
    w: I.In[I.f32, ("K", "N")],
    energy: I.Out[I.f32, ("M",)],
):
    """Return the squared length of each transformed feature vector."""
    features = I.matmul(x, w, acc=I.f32)
    energy[:] = I.sum(features * features, axis=1, acc=I.f32)

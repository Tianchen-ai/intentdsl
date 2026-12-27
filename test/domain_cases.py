"""Different spellings of independent domains used across GPU tests."""
import intentdsl as I


@I.kernel
def rotate_parts(x: I.In[I.f32, (8193,)], y: I.Out[I.f32, (8193,)]):
    y[4097:] = x[:4096]
    y[:99] = x[4096:4195]
    y[99:4097] = x[4195:]


@I.kernel
def swap_strips(x: I.In[I.f32, (13, 519)], y: I.Out[I.f32, (13, 519)]):
    y[:, :200] = x[:, 319:]
    y[:, 200:] = x[:, :319]


@I.kernel
def depth_axes(lhs: I.In[I.f16, (128, 4, 8)], rhs: I.In[I.f16, (4, 8, 256)],
               y: I.Out[I.f16, (128, 256)]):
    y[:, :] = I.cast(I.contract(lhs[:], rhs[:], axes=((1, 2), (0, 1)), acc=I.f32), I.f16)


@I.kernel
def crossed_axes(lhs: I.In[I.f16, (128, 4, 8)], rhs: I.In[I.f16, (8, 4, 256)],
                 y: I.Out[I.f16, (128, 256)]):
    y[:, :] = I.cast(I.contract(lhs[:], rhs[:], axes=((1, 2), (1, 0)), acc=I.f32), I.f16)

"""One deterministic mathematical oracle per author object, exercised on every exit."""

from dataclasses import dataclass
import json
import math
import os
from pathlib import Path
import shutil
import subprocess
from functools import lru_cache
import tempfile


import pytest
from rvv_support import require_backend
torch = pytest.importorskip("torch")
import torch.nn.functional as F
import intentdsl as I
from intentdsl.native import Compiler
from conftest import resolve_compiler_library
from intentdsl.composition import Program
from intentdsl.signature import bind_view
from test_examples_canonical import definitions, formals
from test_elementwise_lowering import target_options
from test_structured_ops_e2e import compile_package, philox_reference
from intentdsl.runtime.kir.binding.torch_views import describe_dtype, torch_dtype


F16, BF, F32, INT = torch.float16, torch.bfloat16, torch.float32, torch.int32
EXITS = ("rvv", "mojo", "triton", "cutile", "bangc")
OBJECTS = {p.id.removeprefix("examples."): p.values[0] for p in definitions()}

# Keep each original numerical case after its dtype-specific definition is merged.
VARIANT_DTYPES = {
    "merge_counts[f32]": ("merge_counts", F32),
    **{f"{name}[f32]": (name, F32) for name in
       ("relu", "softmax", "softmax_row_scale", "softmax_approximate_div")},
    **{f"{name}[bf16]": (name, BF) for name in
       ("flash_attention_backward", "output_inner_product", "key_value_grad", "query_grad")},
}
OBJECTS.update({label: OBJECTS[name] for label, (name, _) in VARIANT_DTYPES.items()})


@dataclass
class Case:
    args: tuple
    expected: tuple


def case(args, *outputs):
    return Case(tuple(args), tuple(x.clone() for x in outputs))


def ints(x):
    return torch.tensor(x, dtype=INT)


def normal(*shape, dtype=F32):
    return (torch.randn(shape) * 0.5).to(dtype)


def row_case(name, dtype):
    if name in ("partitioned_maximum", "merge_maxima", "max_partitions"):
        x = -torch.rand((5, 7))
        parts = F.pad(x, (0, 3), value=-torch.inf)
        if name == "max_partitions":
            return case((x,), parts)
        if name == "merge_maxima":
            return case((parts,), x.amax(1))
        return case((x, 10), x.amax(1))
    x = normal(5, 8, dtype=dtype)
    u = x.float()
    w, bias = normal(8, dtype=dtype), normal(8, dtype=dtype)
    eps = 1e-5
    if name.startswith("relu"):
        return case((x,), x.relu())
    if name == "batched_row_affine":
        src, factor, shift = normal(2, 5, 11), normal(2, 5), normal(2, 5)
        return case((src, factor, shift), src * factor[..., None] + shift[..., None])
    if name.startswith("softmax"):
        return case((x,), u.softmax(-1).to(dtype))
    if name == "transpose":
        return case((x,), x.T)
    if name == "cumsum":
        return case((x,), x.cumsum(-1))
    if name == "swiglu":
        up = normal(*x.shape, dtype=dtype)
        return case((x, up), F.silu(u).to(dtype) * up)
    if name == "rms_norm":
        return case((x, w, 1 / 8, eps), F.rms_norm(u, (8,), w, eps))
    if name in ("layer_norm", "layer_norm_welford"):
        params = (1 / 8, eps) if name == "layer_norm" else (eps,)
        return case((x, w, bias, *params), F.layer_norm(u, (8,), w, bias, eps))
    if name == "fused_add_rms_norm":
        residual = normal(*x.shape, dtype=BF)
        rounded = x + residual
        return case(
            (x, residual, w, 1 / 8, eps, 0.25),
            F.rms_norm(rounded.float(), (8,), w.float() + 0.25, eps).to(BF),
            rounded,
        )
    if name == "dropout":
        h = torch.arange(x.numel(), dtype=INT).reshape(x.shape) * 1103515245 + 17
        a = h ^ (h >> 16)
        b = a ^ (a << 8)
        coins = ((b ^ (b >> 4)) & 2147483647).float() / 2147483647.0
        return case((x, 17, 0.25, 1.25), torch.where(coins > 0.25, x * 1.25, 0))
    if name in ("classification_gradient", "classification_gradient_f32", "regularized_cross_entropy"):
        src = normal(5, 131, dtype=dtype)
        src[0, 3] = src[0, 130] = 10
        labels = torch.tensor([130, -100, 0, 64, 1], dtype=INT if dtype == F32 else torch.int64)
        valid = labels != -100
        loss = F.cross_entropy(src.double(), labels.long(), reduction="none").float()
        if name == "regularized_cross_entropy":
            z = (src.double().logsumexp(-1).square() * 1.e-4 * valid).float()
            return case((src, labels), loss + z, z)
        grad = src.double().softmax(-1) - F.one_hot(labels.long().clamp_min(0), src.size(1))
        pred = torch.where(valid, src.float().argmax(-1), -1).to(labels.dtype)
        return case((src, labels), (grad * valid[:, None]).to(dtype), loss, pred)
    if name == "cross_entropy":
        targets, grad = ints([2, 0, 1, 7, 3]), normal(5)
        loss = F.cross_entropy(u, targets.long(), reduction="none")
        dx = (u.softmax(-1) - F.one_hot(targets.long(), 8)) * grad[:, None]
        return case((x, targets, grad), loss, dx.to(dtype))
    if name == "log_softmax_kl":
        target = normal(5, 8).softmax(-1)
        logp = u.log_softmax(-1)
        return case((x, target), logp, F.kl_div(logp, target, reduction="none").sum(-1))
    if name == "adamw":
        g, p, m, v = normal(7), normal(7), normal(7), normal(7).square()
        mean, var = 0.75 * m + 0.25 * g, 0.875 * v + 0.125 * g.square()
        update = (mean / 0.25) / ((var / 0.125).sqrt() + eps) + 0.125 * p
        return case(
            (g, p, m, v, 0.125, 0.75, 0.875, 0.25, 0.125, eps, 0.125),
            p - 0.125 * update,
            mean,
            var,
        )


def norm_case(name, dtype):
    eps = 1e-5
    if name in ("batch_norm", "batch_norm_training"):
        x = normal(2, 3, 5, dtype=F16)
        gain, bias, mm, mv = normal(3), normal(3), normal(3), normal(3).square()
        var, mean = torch.var_mean(x.float(), dim=(0, 2), unbiased=False)
        inv = (var + eps).rsqrt()
        y = (
            (x.float() - mean[None, :, None]) * (gain * inv)[None, :, None]
            + bias[None, :, None]
        ).half()
        moving = (0.75 * mm + 0.25 * mean, 0.75 * mv + 0.25 * var * 10 / 9)
        result = (
            (y, mean, inv, *moving) if name == "batch_norm" else (*moving, y, mean, inv)
        )
        return case((x, gain, bias, mm, mv, eps, 0.25), *result)
    if name == "merge_affine_gradients":
        a, b = normal(3, 5, dtype=BF), normal(3, 5, dtype=BF)
        return case((a, b), a.float().sum(0), b.float().sum(0))
    if name == "group_merge_gradients":
        a, b = normal(3, 5), normal(3, 5)
        return case((a, b), a.sum(0).half(), b.sum(0).half())
    if name.startswith("group_"):
        x, dy, gain = (
            normal(2, 4, 5, dtype=F16),
            normal(2, 4, 5, dtype=F16),
            normal(4, dtype=F16),
        )
        xv = x.float().reshape(2, 2, 2, 5)
        var, mean = torch.var_mean(xv, dim=(2, 3), unbiased=False)
        mean, inv = mean.half(), (var + eps).rsqrt().half()
        z = (xv - mean.float()[:, :, None, None]) * inv.float()[:, :, None, None]
        g = (dy.float() * gain.float()[None, :, None]).reshape_as(z)
        dx = (
            (
                (g - g.mean((2, 3), True) - z * (z * g).mean((2, 3), True))
                * inv.float()[:, :, None, None]
            )
            .reshape_as(x)
            .half()
        )
        dw = (z.reshape_as(x) * dy.float()).sum((0, 2)).half()
        db = dy.float().sum((0, 2)).half()
        if name == "group_affine_gradient":
            return case((x, dy, mean, inv), dw, db)
        if name == "group_gradient_partials":
            return case((x, dy, gain, mean, inv, 0.1), dx,
                        (z.reshape_as(x) * dy.float()).sum(2), dy.float().sum(2))
        return case(
            (x, dy, gain, mean, inv, 0.1),
            *((dx, dw, db) if name in ("group_norm_backward", "group_norm_backward_partials") else (dx,)),
        )
    x, dy, w = normal(5, 8, dtype=BF), normal(5, 8, dtype=BF), normal(8, dtype=BF)
    if name in ("layer_gradient_rows", "layer_norm_backward"):
        var, mean = torch.var_mean(x.float(), dim=1, unbiased=False)
        inv = (var + eps).rsqrt()
        z = (x.float() - mean[:, None]) * inv[:, None]
        g = dy.float() * w.float()
        dx = ((g - g.mean(-1, True) - z * (g * z).mean(-1, True)) * inv[:, None]).to(BF)
        wp, bp = torch.zeros(2, 8, dtype=BF), torch.zeros(2, 8, dtype=BF)
        ins = (x, dy, w, mean, inv)
        for i in range(5):
            wp[i % 2] = wp[i % 2].float() + (z[i] * dy[i].float()).to(BF).float()
            bp[i % 2] = bp[i % 2].float() + dy[i].float()
        if name == "layer_gradient_rows":
            return case(
                (*ins, torch.zeros_like(wp), torch.zeros_like(bp), 1 / 8), dx, wp, bp
            )
        return case((*ins, 1 / 8, 2), dx, wp.float().sum(0), bp.float().sum(0))
    if name in ("rms_norm_backward", "rms_norm_input_grad", "rms_norm_weight_grad"):
        inv = (x.float().square().mean(-1) + eps).rsqrt()
        z = x.float() * inv[:, None]
        g = dy.float() * w.float()
        dx = ((g - z * (z * g).mean(-1, True)) * inv[:, None]).to(BF)
        dw = (z * dy.float()).sum(0)
        if name == "rms_norm_weight_grad":
            return case((x, dy, inv), dw)
        return case(
            (x, dy, w, 1 / 8, eps), dx, dw if name == "rms_norm_backward" else inv
        )
    if name in (
        "dropout_norm_forward",
        "dropout_norm_backward",
        "dropout_residual_rms_norm",
    ):
        residual, carry = normal(5, 8, dtype=BF), normal(5, 8, dtype=BF)
        uniform = torch.tensor(
            [(philox_reference(17, i) >> 8) * 2**-24 for i in range(40)]
        ).reshape_as(x)
        mask = (uniform < 0.75).float() * 1.25
        summed = (x.float() * mask + residual.float()).to(BF)
        z = summed.float()
        inv = (z.square().mean(-1, True) + eps).rsqrt()
        gain = w.float() + 0.125
        y = (z * inv * gain).to(BF)
        grad = dy.float() * gain
        dr = grad * inv - z * inv.pow(3) * (grad * z).mean(-1, True) + carry.float()
        tail = (17, 0.75, 1.25, 1 / 8, eps, 0.125)
        if name == "dropout_norm_forward":
            return case((x, residual, w, *tail), y, summed)
        grads = ((dr * mask).to(BF), dr.to(BF))
        return case(
            (x, residual, w, dy, carry, *tail),
            *((y, summed, *grads) if name == "dropout_residual_rms_norm" else grads),
        )


def weighted_values(scores, values):
    weights = (scores - scores.amax(-1, keepdim=True)).exp()
    return (weights.to(values.dtype).float() @ values.float()) / weights.sum(
        -1, keepdim=True
    )


def context_case(name, dtype):
    if name == "continuous_gqa_decode":
        q, k, v = normal(2, 4, 6, dtype=F16), normal(2, 9, 2, 6, dtype=F16), normal(2, 9, 2, 5, dtype=F16)
        mask = torch.randint(0, 2, (2, 9, 2), dtype=torch.uint8)
        mask[0, :, 1] = 0
        scores = torch.einsum("bhd,bthd->bht", q.double(), k.repeat_interleave(2, 2).double()) * .5
        valid = mask.repeat_interleave(2, 2).mT.bool()
        weights = scores.masked_fill(~valid, -torch.inf).softmax(-1).nan_to_num()
        out = torch.einsum("bht,bthv->bhv", weights, v.repeat_interleave(2, 2).double())
        return case((q, k, v, mask, .5), out.half())
    if name in ("paged_mla_decode", "paged_latent_fold"):
        q, qr = normal(2, 4, 6, dtype=F16), normal(2, 4, 2, dtype=F16)
        k, kr = normal(5, 3, 2, 6, dtype=F16), normal(5, 3, 2, 2, dtype=F16)
        offsets, pages, lengths = ints([0, 2, 5]), ints([2, 0, 1, 4, 3]), ints([5, 8])
        outputs = []
        for i, group in enumerate((pages[:2], pages[2:])):
            keys = torch.cat((k, kr), -1)[group.long()].flatten(0, 1)[:lengths[i]].repeat_interleave(2, 1)
            queries = torch.cat((q[i], qr[i]), -1)
            s = torch.einsum("hd,thd->ht", queries.double(), keys.double()) * .5
            outputs.append(torch.einsum("ht,thv->hv", s.softmax(-1), keys[..., :6].double()).half())
        return case((q, qr, k, kr, offsets, pages, lengths, .5), torch.stack(outputs))
    if name == "paged_gqa_decode_attention":
        q, k, v = normal(2, 4, 6, dtype=F16), normal(5, 3, 2, 6, dtype=F16), normal(5, 3, 2, 5, dtype=F16)
        offsets, pages, lengths = ints([0, 2, 5]), ints([2, 0, 1, 4, 3]), ints([5, 8])
        outputs = []
        for i, group in enumerate((pages[:2], pages[2:])):
            keys, values = [x[group.long()].flatten(0, 1)[:lengths[i]].repeat_interleave(2, 1).double() for x in (k, v)]
            s = torch.einsum("hd,thd->ht", q[i].double(), keys) * .5
            outputs.append(torch.einsum("ht,thv->hv", s.softmax(-1), values).half())
        return case((q, k, v, offsets, pages, lengths, .5), torch.stack(outputs))
    if name in ("flash_varlen_gqa_prefill", "interval_grouped_causal"):
        q, k, v = normal(9, 4, 6, dtype=F16), normal(9, 2, 6, dtype=F16), normal(9, 2, 5, dtype=F16)
        outputs = []
        for part in (slice(3), slice(3, 9)):
            query, keys, values = [x[part].transpose(0, 1).double() for x in (q, k, v)]
            outputs.append(F.scaled_dot_product_attention(
                query, keys.repeat_interleave(2, 0), values.repeat_interleave(2, 0),
                is_causal=True, scale=.5).transpose(0, 1))
        return case((q, k, v, ints([3, 6]), ints([0, 3, 9]), .5), torch.cat(outputs).half())
    if name in ("token_sparse_mla_prefill", "token_sparse_mla_value_prefill", "indexed_latent_fold"):
        q = normal(3, 2, 5, dtype=BF)
        qr = normal(3, 2, 3, dtype=BF)
        k, kr = normal(7, 5, dtype=BF), normal(7, 3, dtype=BF)
        stats = name == "token_sparse_mla_prefill"
        v = k if stats else normal(7, 6, dtype=BF)
        ids = ints([[3, 3, 4, -1], [0, 6, 7, 0], [-1, 7, -1, -1]])
        keys = torch.cat((k, kr), -1).double()[ids.clamp(0, 6)]
        scores = torch.cat((q, qr), -1).double() @ keys.mT * .5
        scores.masked_fill_(((ids < 0) | (ids >= 7))[:, None], -torch.inf)
        log_mass = scores.logsumexp(-1) / math.log(2)
        peak = (scores.amax(-1) / math.log(2)).nan_to_num(neginf=0)
        out = (scores.softmax(-1).nan_to_num() @ v.double()[ids.clamp(0, 6)]).to(BF)
        if stats:
            return case((q, qr, k, kr, ids, .5), out, peak.float(), log_mass.float())
        return case((q, qr, k, v, kr, ids, .5), out)
    if name in ("merge_context", "merge_context_exp2"):
        p, logs = normal(2, 3, 3, 4, dtype=BF), normal(2, 3, 3)
        logs[..., 1] = -torch.inf
        logs[0, 0, :] = -torch.inf
        p[0, 0, :, :] = 0
        # Empty summaries carry zero values. Evaluate the reference softmax
        # only for rows containing at least one finite log mass.
        valid = torch.isfinite(logs).any(-1)
        weights = torch.zeros_like(logs, dtype=torch.float64)
        weights[valid] = (logs[valid].double() * math.log(2)).softmax(-1)
        out = weights.unsqueeze(-2) @ p.double()
        return case((p, logs), out.squeeze(-2).to(BF))
    if name in ("absorbed_mla_decode", "online_latent_decode", "splitk_mla_decode", "context_partials",
                "online_splitk_mla_decode", "online_context_partials",
                "absorbed_mla_prefill", "mla_prefill", "online_latent_prefill"):
        separate = name in ("mla_prefill", "online_latent_prefill")
        decode = not separate and name != "absorbed_mla_prefill"
        qshape = (2, 4) if decode else (2, 4, 3)
        q, qr = (normal(*qshape, n, dtype=F16) for n in (6, 2))
        k, kr = (normal(2, 7, n, dtype=F16) for n in (6, 2))
        if not decode:
            k, kr = k[:, None], kr[:, None]
        values = normal(2, 1, 7, 5, dtype=F16) if separate else k
        scores = (torch.cat((q, qr), -1).double() @ torch.cat((k, kr), -1).double().mT) * .5
        if not decode:
            scores.masked_fill_(torch.ones(3, 7, dtype=torch.bool).triu(1), -torch.inf)
        y = (scores.softmax(-1) @ values.double()).half()
        if separate:
            return case((q, qr, k, kr, values, .5), y)
        if name == "absorbed_mla_prefill":
            return case((q.transpose(1, 2).contiguous(), qr.transpose(1, 2).contiguous(),
                         k[:, 0], kr[:, 0], .5), y.transpose(1, 2))
        args = (q, qr, k, kr, .5)
        if name in ("context_partials", "online_context_partials"):
            pieces = scores.split(3, -1)
            logs = torch.stack([x.logsumexp(-1) for x in pieces], 2) / math.log(2)
            partial = torch.stack([x.softmax(-1) @ v.double()
                                   for x, v in zip(pieces, values.split(3, 1))], 2)
            return case((*args, 3), logs.float(), partial.half())
        return case((*args, 3) if name in ("splitk_mla_decode", "online_splitk_mla_decode")
                    else args, y)
    if name not in ("attention_sink_prefill", "online_sink_prefill", "attention_sink_decode", "sink_partials",
                    "gemma_gqa_prefill", "gemma_decode", "capped_partials",
                    "windowed_gemma_decode", "window_partials"):
        return
    sink = "sink" in name
    prefill = name.endswith("prefill")
    q = normal(2, 4, 5 if prefill else 1, 6, dtype=BF)
    k, v = (normal(2, 2, 8, n, dtype=BF) for n in (6, 4))
    scores = q.double() @ k.double().repeat_interleave(2, 1).mT * .5
    values = v.double().repeat_interleave(2, 1)
    rows = torch.arange(5)[:, None] if prefill else (4 if sink else 7)
    valid = torch.arange(8) <= rows
    if sink:
        sinks = normal(4, dtype=BF)
        args = (q, k, v, sinks, .5) if prefill else (
            q.squeeze(2), k.transpose(1, 2).contiguous(), v.transpose(1, 2).contiguous(),
            sinks, ints([4]), .5, 3)
    else:
        scores = torch.tanh(scores / .75) * .75
        valid &= torch.arange(8) >= rows - 3
        args = (q, k, v, .5, 3, .75) + (() if prefill else (3,))
    scores = scores.masked_fill(~valid, -torch.inf)
    def piece(s, v, first):
        if first and sink:
            s = torch.cat((s, sinks[None, :, None, None].expand_as(s[..., :1])), -1)
        p = s.softmax(-1).nan_to_num()[..., :v.shape[-2]]
        return s.logsumexp(-1) / math.log(2), p @ v
    if name.endswith("_partials"):
        parts = [piece(s, v, i == 0) for i, (s, v) in
                 enumerate(zip(scores.split(3, -1), values.split(3, -2)))]
        return case(args, torch.cat([l for l, _ in parts], -1).float(),
                    torch.cat([p for _, p in parts], -2).to(BF))
    _, out = piece(scores, values, True)
    return case(args, (out.squeeze(2) if sink and not prefill else out).to(BF))


def attention_case(name, dtype):
    if name == "grouped_attention":
        q, k, v = (normal(*shape, dtype=torch.float16) for shape in (
            (2, 4, 3, 4), (2, 2, 17, 4), (2, 2, 17, 8)))
        logits = q.double() @ k.repeat_interleave(2, dim=1).double().mT
        y = (logits * .5).softmax(-1) @ v.repeat_interleave(2, dim=1).double()
        return case((q, k, v, .5), y.half())
    if name == "causal_attention_f32":
        q, k, v = normal(2, 3, 4), normal(2, 5, 4), normal(2, 5, 3)
        scores = (q @ k.mT) * 0.5
        weights = scores.masked_fill(torch.ones(3, 5, dtype=torch.bool).triu(1), -torch.inf).softmax(-1)
        return case((q, k, v, 0.5), weights @ v)
    if name in ("flash_attention", "attention_ssa"):
        q, k, v = normal(3, 4), normal(5, 4), normal(5, 3)
        return case((q, k, v, 0.5), (0.5 * q @ k.T).softmax(-1) @ v)
    if name not in (
        "attention",
        "attention_training",
        "_training_head",
        "alibi_attention",
        "sliding_window_attention",
        "online_window_attention",
        "attention_unscaled_max",
        "attention_unscaled_max_approximate_exp",
        "output_inner_product",
        "key_value_grad",
        "query_grad",
        "flash_attention_backward",
    ):
        return
    scale = 0.5
    q, k, v = (
        normal(2, 2, 3, 4, dtype=dtype),
        normal(2, 1, 5, 4, dtype=dtype),
        normal(2, 1, 5, 3, dtype=dtype),
    )
    dy = normal(2, 2, 3, 3, dtype=dtype)
    scores = q.float() @ k.float().mT * scale
    distance = torch.arange(5) - torch.arange(3)[:, None]
    mask = distance <= 0
    inputs = (q, k, v)
    slopes = torch.tensor([0.125, 0.375])
    if name == "alibi_attention":
        scores += slopes[None, :, None, None] * distance
        inputs += (slopes,)
    if name in ("sliding_window_attention", "online_window_attention"):
        mask &= distance > -2
    scores = scores.masked_fill(~mask, -torch.inf)
    y = weighted_values(scores, v).to(dtype)
    logs = scores.logsumexp(-1)
    delta = (dy.float() * y.float()).sum(-1)
    if name == "output_inner_product":
        return case((y, dy), delta)
    if name in ("query_grad", "key_value_grad", "flash_attention_backward"):
        prob = scores.softmax(-1)
        dp = dy.float() @ v.float().mT
        ds = (prob * (dp - delta[..., None])).to(dtype).float()
        dq = (ds @ k.float() * scale).to(dtype)
        dk = (ds.mT @ q.float() * scale).sum(1, True).to(dtype)
        dv = (prob.to(dtype).float().mT @ dy.float()).sum(1, True).to(dtype)
        if name == "flash_attention_backward":
            return case((*inputs, y, dy, logs, scale), dq, dk, dv)
        return case(
            (*inputs, dy, logs, delta, scale),
            *((dk, dv) if name == "key_value_grad" else (dq,)),
        )
    args = (
        (*inputs, scale, 2) if name in ("sliding_window_attention", "online_window_attention")
        else (*inputs, scale)
    )
    return case(
        args, *((y, logs) if name in ("attention_training", "_training_head") else (y,))
    )


def layout_case(name, dtype):
    if name in ("block_causal_attention", "varlen_block_causal_attention",
                "paired_block_fold", "interval_paired_block_fold"):
        varlen = name.startswith(("varlen", "interval_"))
        dims = (14, 2) if varlen else (2, 8, 2)
        q, k, v = [normal(*dims, d, dtype=F16) for d in (4, 4, 3)]
        out = torch.empty_like(v)
        for sl in ([slice(0, 8), slice(8, 14)] if varlen else [0, 1]):
            half = len(q[sl]) // 2
            for i, query in enumerate(q[sl]):
                block = (i % half) // 2 * 2
                indices = (list(range(block, min(half, block+2))) if i < half else [])
                indices += list(range(half, min(2*half, half+block+(2 if i >= half else 0))))
                scores = torch.einsum("hd,thd->ht", query.float(), k[sl][indices].float()) * .5
                out[sl][i] = torch.einsum("ht,thv->hv", scores.softmax(-1), v[sl][indices].float())
        extra = (ints([0, 8, 14]),) if varlen else ()
        return case((q, k, v, *extra, .5, 2), out)
    if name == "varlen_gqa_decode_with_sink_logits":
        q, k, v = [normal(*shape, dtype=F16) for shape in ((2,4,4),(70,2,4),(70,2,3))]
        sink, logs, out = torch.rand(4), torch.zeros(2,4,64), torch.empty(2,4,3)
        for b, sl in enumerate((slice(0, 3), slice(3, 70))):
            scores = torch.einsum("hd,thd->ht", q[b].float(), k[sl].float().repeat_interleave(2, 1)) * .5
            p = (scores - scores.amax(-1, keepdim=True)).exp()
            p /= p.sum(-1, keepdim=True) + sink[:, None]
            out[b] = torch.einsum("ht,thv->hv", p, v[sl].float().repeat_interleave(2, 1))
            for j, group in enumerate(p.split(64, 1)):
                logs[b, :, j] = group.amax(1)
        return case((q, k, v, ints([0,3,70]), sink, .5), out.half(), logs)
    if name not in ("native_sparse_attention", "sparse_decode_parts", "block_sparse_gqa_decode",
                    "selected_block_partials", "online_block_sparse_gqa_decode"):
        return
    q, k, v = [normal(1, 5, h, d, dtype=F16) for h, d in ((4,4), (2,4), (2,3))]
    ids = ints([[[2,0,1], [1,0,2]]])
    if name == "native_sparse_attention":
        selected = ids[:, None].expand(1, 5, 2, 3).contiguous()
        scores = torch.einsum("bthd,bkhd->bhtk", q.float(), k.repeat_interleave(2,2).float()) * .5
        p = scores.masked_fill(torch.ones(5,5).triu(1).bool(), -torch.inf).softmax(-1)
        out = torch.einsum("bhtk,bkhv->bthv", p, v.repeat_interleave(2,2).float())
        return case((q, k, v, selected, .5, 2), out.half())
    q = q[:, 0].contiguous()
    logs, parts = torch.empty(1,4,2), torch.empty(1,4,2,3)
    for h in range(4):
        for s, blocks in enumerate(ids[0,h//2].split([1,2])):
            pos = [i for j in blocks.tolist() for i in (2*j,2*j+1) if i < 5]
            scores = k[0,pos,h//2].float() @ q[0,h].float() * .5
            logs[0,h,s] = scores.logsumexp(0)
            parts[0,h,s] = weighted_values(scores, v[0,pos,h//2])
    args = (q, k, v, ids, ints([5]), ints([0,1,3]), .5, 2)
    if name in ("sparse_decode_parts", "selected_block_partials"):
        return case(args, logs / math.log(2), parts)
    return case(args, (logs.softmax(2)[...,None] * parts).sum(2).half())


def split_case(name, dtype):
    if name in ("merge_splits", "merge_log2_splits", "merge_grouped"):
        p, logs = normal(2, 3, 2, 4, dtype=dtype), normal(2, 3, 2)
        weights = (logs * (1 if name == "merge_splits" else math.log(2))).softmax(-1)
        y = (weights[..., None] * p.float()).sum(-2)
        return case(
            (p, logs), y.unsqueeze(-2).to(BF) if name == "merge_grouped" else y.half()
        )
    if name in ("grouped_partials", "grouped_flash_decode"):
        q, k, v = (
            normal(2, 2, 1, 4, dtype=BF),
            normal(2, 1, 5, 4, dtype=BF),
            normal(2, 1, 5, 3, dtype=BF),
        )
        scores = q.float() @ k.float().mT * 0.5
        logs = torch.cat([s.logsumexp(-1) for s in scores.split(3, -1)], -1)
        partial = torch.cat(
            [
                weighted_values(s, vp)
                for s, vp in zip(scores.split(3, -1), v.split(3, -2))
            ],
            -2,
        ).to(BF)
        merged = (logs.softmax(-1)[..., None] * partial.float()).sum(-2, True).to(BF)
        return case(
            (q, k, v, 0.5, 3),
            *(
                (logs / math.log(2), partial)
                if name == "grouped_partials"
                else (merged,)
            ),
        )
    if name not in (
        "paged_decode",
        "paged_online_decode",
        "paged_online_partials",
        "splitk_paged_gqa_decode",
        "splitk_paged_online_decode",
        "paged_partials",
        "latent_partials",
        "paged_mla_decode_partials",
        "paged_latent_summaries",
        "paged_latent_split",
    ):
        return
    latent = name in ("latent_partials", "paged_mla_decode_partials", "paged_latent_summaries", "paged_latent_split")
    q, qr = normal(2, 2, 4, dtype=F16), normal(2, 2, 3, dtype=F16)
    k, v = normal(6, 2, 1, 4, dtype=F16), normal(6, 2, 1, 3, dtype=F16)
    pages, table, lengths, cuts = (
        ints([0, 3, 6]),
        ints([4, 2, 0, 1, 5, 3]),
        ints([5, 6]),
        ints([0, 1, 3, 4, 6]),
    )
    partial = torch.empty(2, 2, 2, 4 if latent else 3)
    logs = torch.empty(2, 2, 2)
    for b, length in enumerate(lengths.tolist()):
        ids = table[pages[b] : pages[b + 1]].long()
        keys = k[ids, :, 0, :].flatten(0, 1)[:length]
        vals = v[ids, :, 0, :].flatten(0, 1)[:length]
        score = q[b].float() @ keys.float().T
        if latent:
            score += qr[b].float() @ vals.float().T
            vals = keys
        boundary = (length + 1) // 2 if latent else 2
        for s, sl in enumerate((slice(0, boundary), slice(boundary, None))):
            logits = score[:, sl] * 0.5
            logs[b, :, s] = logits.logsumexp(-1)
            partial[b, :, s] = weighted_values(logits, vals[sl])
    out = (logs.softmax(-1)[..., None] * partial).sum(-2).half()
    args = (
        (q, qr, k, v, pages, table, lengths, 0.5)
        if latent
        else (q, k, v, pages, table, lengths, cuts, 0.5)
    )
    if name.endswith("mla_decode_partials") or name == "paged_latent_split":
        return case((*args, 2), out)
    if name in ("paged_decode", "paged_online_decode"):
        return case(args, out)
    if name in ("splitk_paged_gqa_decode", "splitk_paged_online_decode"):
        return case(args, (logs.softmax(-1)[..., None] * partial.to(BF).float()).sum(-2).to(BF))
    return case(args, logs if latent else logs / math.log(2), partial)


def indexing_case(name, dtype):
    if name == "roi_align_center_sample":
        feature = normal(2, 3, 9, 13)
        regions = torch.tensor([[1., 0., 1., 11., 7.], [0., 8., 6., 12., 8.]])
        u = (torch.arange(7) + .5) / 7
        xx, yy = ((regions[:, i, None] * (1-u) + regions[:, i+2, None] * u) for i in (1, 2))
        grid = torch.stack([(xx / 6 - 1)[:, None, :].expand(-1, 7, 7),
                            (yy / 4 - 1)[:, :, None].expand(-1, 7, 7)], -1)
        return case((feature, regions), F.grid_sample(feature.flip(0), grid, align_corners=True))
    if name == "greedy_nms":
        boxes = torch.tensor([[[0., 0., 2., 2.], [.1, .2, 2., 2.], [3., 3., 4., 4.], [3., 3., 4., 4.]]])
        return case((boxes, .5), torch.tensor([[True, False, True, False]]))
    if name == "radix2_fft":
        x, y = normal(3, 16), normal(3, 16)
        angle = -math.pi * torch.arange(8)[None, :] / (2 ** torch.arange(4)[:, None])
        expected = torch.fft.fft(torch.complex(x, y))
        return case((x, y, angle.cos(), angle.sin()), expected.real, expected.imag)
    if name == "unique_consecutive":
        v = ints([[0, 2, 2, 2, 0, 8, 8], [4, 4, -1, -1, -1, 7, 9]])
        lengths = torch.ones_like(v)
        unique = ints([[0, 2, 0, 8, 0, 0, 0], [4, -1, 7, 9, 0, 0, 0]])
        inv = ints([[0, 1, 1, 1, 2, 3, 3], [0, 0, 1, 1, 1, 2, 3]])
        runs = ints([[1, 3, 1, 2, 0, 0, 0], [2, 3, 1, 1, 0, 0, 0]])
        return case((v, lengths), unique, inv, ints([4, 4]), runs + lengths)
    if name in ("nested_means", "indexed_means", "sentence_means", "document_means",
                "nested_jagged_mean_pool", "nested_jagged_mean_pool_split", "nested_jagged_mean_pool_indexed"):
        docs, offsets = ints([0, 2, 4]), ints([0, 1, 4, 6, 11])
        values = normal(11, 5)
        indexed = name in ("indexed_means", "nested_jagged_mean_pool_indexed")
        si = ints([2, 0, 3, 1]) if indexed else torch.arange(4, dtype=INT)
        ti = ints([0, 0, 2, 7, 10, 3, 8, 1, 4, 6, 10]) if indexed else torch.arange(11, dtype=INT)
        chunks = values[ti].split((1, 3, 2, 5))
        sums = torch.stack([x.sum(0) for x in chunks])
        sentences = torch.stack([x.mean(0) for x in chunks])
        documents = torch.stack([torch.cat([chunks[i] for i in s]).mean(0) for s in si.split(2)])
        if name == "sentence_means":
            return case((offsets, values), sums, sentences)
        if name == "document_means":
            return case((docs, offsets, sums), documents)
        args = (docs, offsets, si, ti, values) if indexed else (docs, offsets, values)
        return case(args, sentences, documents)
    if name in ("paired_cache_updates", "separate_cache_updates", "store_cache_plane"):
        k, v = normal(4, 3, 7, dtype=F16), normal(4, 3, 7, dtype=F16)
        slots = ints([3, 2, 7, 0])
        keys, values = normal(3, 3, 3, 7, dtype=F16), normal(3, 3, 3, 7, dtype=F16)
        def update(plane, src):
            return plane.flatten(0, 1).index_copy(0, slots.long(), src).view_as(plane)
        if name == "store_cache_plane":
            return case((k, slots, keys), update(keys, k))
        return case((k, v, slots, keys, values), update(keys, k), update(values, v))
    if name == "padded_rope_cache_update":
        packed, lengths = normal(2, 7, 8, dtype=F16), ints([2, 5])
        storage = normal(46, 8, dtype=F16)
        expected = storage.clone()
        pos = lengths.long() - 1
        angles = pos[:, None, None] * (10000. ** (-torch.arange(4) / 4.)) / 2.
        left, right = packed[:, :5].float().chunk(2, -1)
        z = torch.complex(left, right) * torch.exp(1j * angles)
        rotated = torch.cat((z.real, z.imag), -1).half()
        expected[:6] = rotated[:, :3].flatten(0, 1)
        expected[6:26].view(2, 5, 2, 8)[torch.arange(2), pos] = rotated[:, 3:]
        expected[26:].view(2, 5, 2, 8)[torch.arange(2), pos] = packed[:, 5:]
        return case((packed, lengths, storage, 10000., 2., 2), expected)
    ids = ints([[2, 0], [1, 2], [0, 2], [1, 0]])
    flat = ids.flatten()
    counts = flat.bincount(minlength=4).int()
    widths = (counts + 2) // 3 * 3
    offsets = F.pad(widths.cumsum(0, dtype=INT), (1, 0))
    blocks = torch.repeat_interleave(torch.arange(4, dtype=INT), widths // 3)
    routes = torch.full((flat.numel() + 8,), flat.numel(), dtype=INT)
    for expert, lo in enumerate(offsets[:-1]):
        where = (flat == expert).nonzero().flatten().int()
        routes[lo : lo + len(where)] = where
    if name == "count_routes":
        initial = ints([1, 3, 2, 4])
        return case((ids, initial), counts + initial)
    if name == "aligned_offsets":
        return case((counts, 3), offsets, offsets[-1:])
    if name == "mark_route_blocks":
        return case((offsets, torch.full_like(blocks, -1), 3), blocks)
    if name == "place_routes":
        return case(
            (ids, offsets, counts * 0, torch.full_like(routes, flat.numel())),
            counts,
            routes,
        )
    if name == "align_with_scratch":
        return case((ids, counts * 0, counts * 0, torch.full_like(routes, flat.numel()),
                     torch.full_like(blocks, -1), 3), routes, blocks, offsets[-1:])
    if name == "moe_alignment_into":
        return case(
            (ids, torch.full_like(blocks, -1), 4, 3), routes, blocks, offsets[-1:]
        )
    if name == "align_routes":
        expected_routes = torch.full((routes.numel(),), -17, dtype=torch.long)
        expected_routes[: offsets[-1]] = routes[: offsets[-1]].long()
        return case((flat.long(), 3), offsets.long(), expected_routes)
    if name == "nonzero":
        x = ints([[0, -2, 0, 3, 4], [1, 0, 0, 0, 0], [0, 0, 0, 0, 0]]).float()
        indices = torch.full_like(x, -1, dtype=INT)
        for i, row in enumerate(x):
            selected = row.nonzero().flatten()
            indices[i, : len(selected)] = selected
        return case((x,), indices, x.count_nonzero(-1).int())
    if name in (
        "histogram",
        "histogram_from_indices",
        "count_partitions",
        "count_index_parts",
        "merge_counts",
    ):
        samples = torch.tensor([1.25, -2.0, 1.75, 4.0, 7.0, -0.25, 2.0])
        if name in ("histogram_from_indices", "count_index_parts"):
            samples = samples.long()
        program = name.startswith("histogram")
        span = 8 if program else 4
        counts = torch.stack(
            [
                t[(t >= 0) & (t < 5)].bincount(minlength=5)
                for t in samples.long().split(span)
            ]
        ).int()
        bins = counts.sum(0, dtype=INT)
        if program:
            return case(
                (samples, 5, span), bins.float() if name.endswith("indices") else bins
            )
        if name.startswith("merge"):
            return case((counts,), bins.float() if dtype == F32 else bins)
        return case((samples, span), counts)
    offsets, indices = ints([0, 2, 3, 7]), ints([4, 1, 4, 3, 0, 0, 2])
    x = normal(5, 4)
    if name == "embedding":
        return case((x.to(BF), indices.long()), x.to(BF)[indices.long()])
    if name in ("embedding_bag", "embedding_bag_rows"):
        return case(
            (x, indices, offsets),
            F.embedding_bag(
                indices.long(), x, offsets.long(), mode="mean", include_last_offset=True
            ),
        )
    if name.lstrip("_") == "jagged_mean":
        data = normal(7, 4)
        return case(
            (data, offsets),
            torch.stack([chunk.mean(0) for chunk in data.split([2, 1, 4])]),
        )
    if name.lstrip("_") == "csr_spmv":
        data, v = normal(7), normal(5)
        terms = data * v[indices.long()]
        return case(
            (offsets, indices, data, v),
            torch.stack([chunk.sum() for chunk in terms.split([2, 1, 4])]),
        )
    if name.startswith("index_add"):
        src = normal(7, 4)
        if name == "index_add_copy":
            return case((x,), x)
        args = (indices, src, x) if name.endswith("accumulate") else (x, indices, src)
        return case(args, x.index_add(0, indices, src))
    if name in ("_topk_rows", "topk_rows", "insertion_top_k"):
        logits = normal(3, 7)
        logits[0] = torch.tensor([1.0, 1.0, 2.0, -2.0, -3.0, -4.0, -5.0])
        logits[1] = torch.tensor(
            [2.0, -torch.inf, 1.0, -torch.inf, -torch.inf, -torch.inf, -torch.inf]
        )
        idx = torch.argsort(logits, descending=True, stable=True)[:, :3]
        return case(
            (logits, 3) if name == "topk_rows" else (logits,),
            logits.gather(1, idx),
            idx if name == "insertion_top_k" else idx.int(),
        )
    if name.startswith("radix_pass"):
        keys = ints([[9, 3, 8, 7, 6, 13, 2], [1, 6, 5, 9, 2, 10, 1]])
        values = torch.arange(keys.numel(), dtype=INT).reshape_as(keys)
        digits = (keys // 2) % 4
        counts = F.one_hot(digits.long(), 4).sum(1).int()
        ends = counts.cumsum(-1, dtype=INT)
        offsets = F.pad(ends, (1, 0))
        idx = digits.argsort(stable=True)
        k, v = keys.gather(1, idx), values.gather(1, idx)
        if name == "radix_pass":
            return case((keys, values, 2, 4), k, v, offsets)
        return case(
            (keys, values, counts * 0, counts * 0, 2), counts, ends, offsets, k, v
        )


def matrix_case(name, dtype):
    if name == "grouped_weight_gradient":
        x, dy = normal(9, 5, dtype=F16), normal(9, 7, dtype=F16)
        cuts = ints([0, 2, 2, 9])
        a, b = x.double().split([2, 0, 7]), dy.double().split([2, 0, 7])
        return case((x, dy, cuts), torch.stack([l.T @ r for l, r in zip(a, b)]).half())
    if name == "mix_residual":
        x, y = normal(3, 4, 11, dtype=BF), normal(3, 11, dtype=BF)
        p, m = normal(3, 4), normal(3, 4, 4)
        mixed = torch.einsum("bij,bjd->bid", m, x.float())
        return case((x, y, p, m), (mixed + p[:, :, None] * y[:, None].float()).to(BF))
    if name == "balance_logits":
        x = normal(7, 4, 4)
        z = x.double().exp()
        for _ in range(20):
            z /= z.sum(-1, keepdim=True)
            z /= z.sum(-2, keepdim=True)
        return case((x, 20), z.float())
    if name in ("projection_moments", "normalize_mixes", "split_projection_rms"):
        x, w, b = normal(7, 11, dtype=BF), normal(11, 8, dtype=BF), normal(8, dtype=BF)
        xs, ws = x.float().split(4, 1), w.float().split(4, 0)
        pieces = torch.stack([a @ c for a, c in zip(xs, ws)])
        squares = torch.stack([a.square().sum(1) for a in xs])
        if name == "projection_moments":
            return case((x, w), pieces, squares)
        rms = x.float().square().mean(1, keepdim=True).sqrt()
        z = (x.float() @ w.float()) / rms + b.float()
        z[:, :2] = z[:, :2].sigmoid()
        z[:, 2:4] = 2 * z[:, 2:4].sigmoid()
        args = (pieces, squares, b, 11, 2) if name == "normalize_mixes" else (x, w, b, 3, 2)
        return case(args, z.to(BF), rms)
    if name in (
        "gemm",
        "gemm_nt",
        "batched_gemm",
        "batched_gemm_subnormal_ftz",
        "qkv_projection",
    ):
        a = normal(*((2, 3, 5) if name.startswith("batched") else (3, 5)), dtype=dtype)
        b = normal(
            *(
                (2, 5, 4)
                if name.startswith("batched") or name == "qkv_projection"
                else ((4, 5) if name == "gemm_nt" else (5, 4))
            ),
            dtype=dtype,
        )
        return case(
            (a, b), (a.float() @ (b.T if name == "gemm_nt" else b).float()).to(dtype)
        )
    if name == "int8_gemm":
        a, b = torch.randint(-8, 8, (3, 7), dtype=torch.int8), torch.randint(
            -8, 8, (7, 4), dtype=torch.int8
        )
        bias = ints([2, 3, -1, 1])
        return case((a, b, bias), a.int() @ b.int() + bias)
    if name == "ragged_gemm":
        x, bank = normal(5, 4, dtype=F16), normal(3, 4, 3, dtype=F16)
        return case(
            (x, ints([0, 2, 3, 5]), bank),
            torch.cat(
                [a.float() @ b.float() for a, b in zip(x.split([2, 1, 2]), bank)]
            ).half(),
        )
    if name.lstrip("_") == "expert_projection":
        x, w = normal(3, 5, dtype=BF), normal(2, 4, 5, dtype=BF)
        routes = ints([3, 0, 4, 2, 5, 1])
        expert = torch.empty(6, dtype=torch.long)
        expert[routes.long()] = torch.tensor([0, 0, 0, 1, 1, 1])
        out = torch.einsum("tk,thnk->thn", x.float(), w[expert.view(3, 2)].float()).to(
            BF
        )
        return case((x, ints([0, 3, 6]), routes, w), out)
    if name.startswith("triangular_solve"):
        rhs = normal(2, 4, 3)
        if name.endswith("copy"):
            return case((rhs,), rhs)
        l = normal(2, 4, 4).tril(-1) + 2 * torch.eye(4)
        return case((l, rhs), torch.linalg.solve_triangular(l, rhs, upper=False))
    if name == "depthwise_conv2d":
        x, w, b = normal(2, 3, 4, 7), normal(3, 3, 3), normal(3)
        return case((x, w, b), F.conv2d(x, w[:, None], b, padding=1, groups=3))
    if name in ("rope", "rope_prefix", "rotary_embedding_flat", "rotary_embedding_equivalent_index", "qk_norm_rope"):

        def rotate(x, c, s):
            l, r = x.chunk(2, -1)
            return torch.cat([l * c - r * s, r * c + l * s], -1)

        if name in ("rotary_embedding_flat", "rotary_embedding_equivalent_index"):
            x, c, s = (
                normal(6, 8, dtype=F16),
                normal(2, 4, dtype=F16),
                normal(2, 4, dtype=F16),
            )
            return case(
                (x, c, s),
                rotate(x, c.repeat_interleave(3, 0), s.repeat_interleave(3, 0)).reshape(
                    6, 2, 4
                ),
            )
        q, k = normal(2, 2, 3, 8, dtype=dtype), normal(2, 1, 3, 8, dtype=dtype)
        if name == "rope_prefix":
            c, s = normal(1, 3, 6, dtype=dtype), normal(1, 3, 6, dtype=dtype)
            def prefix(x):
                first = rotate(x[..., :6].float(), c[..., :3].float(), s[..., :3].float())
                return torch.cat((first.to(dtype), x[..., 6:]), -1)
            return case((q, k, c, s), prefix(q), prefix(k))
        if name == "rope":
            c, s = normal(1, 3, 8, dtype=dtype), normal(1, 3, 8, dtype=dtype)
            return case(
                (q, k, c, s), *(rotate(x, c[..., :4], s[..., :4]) for x in (q, k))
            )
        qw, kw, c, s = (
            normal(8, dtype=BF),
            normal(8, dtype=BF),
            normal(3, 4, dtype=BF),
            normal(3, 4, dtype=BF),
        )
        return case(
            (q, k, qw, kw, c, s, 1 / 8, 1e-5),
            *(
                rotate(
                    F.rms_norm(x.float(), (8,), w.float(), 1e-5), c.float(), s.float()
                ).to(BF)
                for x, w in ((q, qw), (k, kw))
            ),
        )


def delta_case(name, dtype):
    if name not in ("chunk_gated_delta", "unit_lower_solve") and not name.startswith("delta_"):
        return
    b, t, h, k, v, span = 2, 11, 2, 5, 3, 4
    q, keys = [normal(b, t, h, k, dtype=BF) * .2 for _ in range(2)]
    values = normal(b, t, h, v, dtype=BF) * .2
    gate = -torch.rand(b, t, h).to(BF) / 2
    beta = torch.rand_like(gate)
    count = (t + span - 1) // span
    prefix = torch.empty(b, h, count, span)
    coeff = torch.zeros(b, h, count, span, span)
    combined = torch.zeros(b, h, count, span, k + v)
    solved = torch.zeros_like(combined)
    weighted = torch.empty(b, h, t, k, dtype=BF)
    updates = torch.empty(b, h, t, v, dtype=BF)
    for start in range(0, t, span):
        sl = slice(start, min(start + span, t))
        a = gate[:, sl].double().transpose(1, 2).cumsum(2)
        strength = beta[:, sl].double().transpose(1, 2).unsqueeze(-1)
        x = keys[:, sl].double().transpose(1, 2)
        z = values[:, sl].double().transpose(1, 2)
        coupling = (strength * (x @ x.mT) * torch.exp(a[..., None] - a[..., None, :])).tril(-1)
        block, rows = start // span, a.size(2)
        prefix[:, :, block, :rows] = a
        prefix[:, :, block, rows:] = a[:, :, -1:]
        coeff[:, :, block, :rows, :rows] = coupling
        rhs = torch.cat([x * a.exp()[..., None], z], -1) * strength
        sol = torch.linalg.solve_triangular(coupling + torch.eye(a.size(2)), rhs, upper=False)
        weighted[:, :, sl], updates[:, :, sl] = sol.split([k, v], dim=-1)
        combined[:, :, block, :rows] = rhs
        solved[:, :, block, :rows] = sol
    if name == "delta_prefix":
        return case((gate,), prefix)
    scale = k ** -0.5

    def panels(x):
        a = F.pad(x.transpose(1, 2), (0, 0, 0, count * span - t))
        return a.reshape(b, h, count, span, -1).permute(2, 0, 1, 3, 4).reshape(-1, span, a.size(-1))

    qx, kx = panels((q.float() * scale).to(BF)), panels(keys)
    scores = qx.float() @ kx.float().mT
    g = prefix.permute(2, 0, 1, 3).reshape(-1, span)
    decay = g[:, -1].exp()
    if name == "delta_inputs":
        return case((q, keys, scale), qx, kx)
    if name == "delta_scores":
        return case((qx, kx), scores)
    if name == "delta_factors":
        return case((kx.float() @ kx.float().mT, beta, prefix), coeff)
    def grouped(x):
        return x.reshape(count, b, h, *x.shape[1:])

    w = grouped(panels(weighted.transpose(1, 2)))
    u = grouped(panels(updates.transpose(1, 2)))
    wq = grouped((qx.float() * g.exp()[..., None]).to(BF))
    wk = grouped((kx.float() * (g[:, -1:] - g).exp()[..., None]).to(BF))
    weights = grouped((scores * (g[..., None] - g[:, None]).exp()).tril().to(BF))
    entry = prefix.exp()
    end = (prefix[..., -1:] - prefix).exp()
    if name == "delta_panels":
        return case((qx, kx, entry, end, solved), w, wq, wk, u)
    if name == "delta_decay":
        return case((prefix,), entry, end, decay.reshape(count, b, h))
    if name == "delta_prepare":
        return case((q, keys, values, gate, beta, scale, False, False),
                    w, u, wq, weights, wk, decay.reshape(count, b, h))
    if name == "delta_weights":
        return case((scores, prefix), weights)
    if name == "delta_output":
        y = normal(b, t, h, v, dtype=BF)
        return case((grouped(panels(y)),), y)
    if name == "delta_recurrence":
        a = torch.zeros((b, h, k, v), dtype=torch.float64)
        out = torch.empty_like(u)
        d = decay.reshape(count, b, h)
        for i in range(count):
            entry = a.to(BF).double()
            residual = (u[i].double() - w[i].double() @ entry).to(BF).double()
            out[i] = (wq[i].double() @ entry + weights[i].double() @ residual).to(BF)
            a = a * d[i, :, :, None, None] + wk[i].double().mT @ residual
        linear = out.permute(1, 0, 3, 2, 4).reshape(b, count * span, h, v)
        return case((w, u, wq, weights, wk, d), linear[:, :t], a.float())
    if name == "delta_rhs":
        return case((keys, values, beta, entry), combined)
    if name == "unit_lower_solve":
        return case((coeff, combined), solved)
    state = torch.zeros(b, h, k, v, dtype=torch.float64)
    seq = torch.empty_like(values)
    # Check the authored BF16 matrix boundaries with an independent FP64
    # triangular solve above. Reconstruct the output one token at a time.
    for start in range(0, t, span):
        sl = slice(start, min(start + span, t))
        x = keys[:, sl].double().transpose(1, 2)
        a = gate[:, sl].double().transpose(1, 2).cumsum(2)
        entry = state.to(BF).double()
        residue = (updates[:, :, sl].double() - weighted[:, :, sl].double() @ entry).to(BF).double()
        for j in range(a.shape[-1]):
            query = (q[:, start + j].double() * scale).to(BF).double().unsqueeze(-2)
            prior = (query * a[..., j, None, None].exp()).to(BF).double() @ entry
            scores = query @ x[:, :, :j+1].mT
            decay = (a[..., j:j+1] - a[..., :j+1]).exp().unsqueeze(-2)
            seq[:, start+j] = (prior + (scores * decay).to(BF).double() @ residue[:, :, :j+1]).squeeze(-2)
        end_decay = (a[..., -1:] - a).exp().unsqueeze(-1)
        state = state * a[..., -1, None, None].exp() + (x * end_decay).to(BF).double().mT @ residue
    return case((q, keys, values, gate, beta, scale, span), seq, state.float())


def recurrence_case(name, dtype):
    if name in ("packed_convolution", "packed_final_state", "varlen_causal_conv1d"):
        x = normal(7, 5, dtype=BF)
        offsets = torch.tensor([0, 5, 7])
        chunks = ints([[0, 0], [0, 1], [1, 0]])
        w, b = normal(5, 4), normal(5)
        states, ys = [], []
        for seq in x.split((5, 2)):
            padded = F.pad(seq.float().T, (3, 0))
            ys.append(F.silu(F.conv1d(padded, w[:, None], b, groups=5).T).to(BF))
            states.append(padded.T[-4:].to(BF))
        if name == "packed_final_state":
            return case((x, offsets), torch.stack(states))
        args = (x, offsets, chunks, w, b, 3)
        if name == "packed_convolution":
            return case(args, torch.cat(ys))
        return case(args, torch.cat(ys), torch.stack(states))
    if name == "segmented_moments":
        x = torch.arange(3 * 67, dtype=torch.int32).reshape(3, 67) % 9 - 4
        keep = torch.ones_like(x)
        keep[1, :] = 0
        keep[2, [0, 31, 32, 64, 66]] = 0
        a, b = torch.zeros_like(x), torch.zeros_like(x)
        for i in range(x.shape[1]):
            a[:, i] = a[:, i-1] * keep[:, i] + x[:, i]
            b[:, i] = b[:, i-1] * keep[:, i] + x[:, i].square()
        return case((x, keep), a, b)
    if name in ("ordered_product_prefix", "ordered_prefix_nested"):
        x = normal(3, 7, 11)
        return case((x,), x.double().flatten(1).cumsum(-1).float().reshape_as(x))
    if name == "conv1d_same":
        x, w = normal(7, 31, dtype=dtype), normal(5, dtype=dtype)
        return case((x, w), F.conv1d(x.float()[:, None], w.float()[None, None], padding=2)[:, 0].to(dtype))
    if name in ("conv2d_same", "conv2d_reduce_order"):
        x, w = normal(2, 9, 11, dtype=dtype), normal(3, 3, dtype=dtype)
        return case((x, w), F.conv2d(x.float()[:, None], w.float()[None, None], padding=1)[:, 0].to(dtype))
    if name in ("mamba_chunk_scan", "seeded_chunk_scan"):
        # Include a short last chunk and a nonzero incoming state.
        cb = normal(2, 3, 2, 4, 4, dtype=BF) * .125
        x, basis = normal(2, 11, 4, 5, dtype=BF), normal(2, 11, 2, 3, dtype=BF)
        dt = torch.rand(2, 4, 3, 4)
        decay = -torch.rand_like(dt).cumsum(-1)
        previous = normal(2, 3, 4, 5, 3)
        residual = normal(4)
        y = torch.empty_like(x)
        for t in range(11):
            c, i = divmod(t, 4)
            for h in range(4):
                step = decay[:, h, c, i]
                carried = torch.einsum("bn,bpn->bp", basis[:, t, h // 2].float(),
                                       previous[:, c, h].to(BF).float())
                alpha = cb[:, c, h // 2, i, :i + 1].float() * dt[:, h, c, :i + 1]
                alpha *= (step[:, None] - decay[:, h, c, :i + 1]).exp()
                accum = torch.einsum("bt,btp->bp", alpha.to(BF).float(), x[:, 4 * c:t + 1, h].float())
                y[:, t, h] = carried * step.exp()[:, None] + accum + x[:, t, h].float() * residual[h]
        return case((cb, x, dt, decay, basis, previous, residual), y)
    if name == "collision_mass":
        x = normal(7, 129)
        mask = torch.rand_like(x) > 0.25
        mask[0] = False
        mask[1, :64] = False
        x[~mask] = float("nan")
        scores = x.double().masked_fill(~mask, -torch.inf)
        safe = scores.amax(1, keepdim=True).nan_to_num(neginf=0.)
        p = (scores - safe).exp()
        total = p.sum(1)
        prob = (p / total.clamp_min(1.)[:, None]).square().sum(1)
        return case((x, mask.int()), prob.float(), total.float())
    if name == "parallel_queues":
        a = torch.randint(-3, 6, (4, 129), dtype=INT)
        initial = torch.tensor([0, 3, 8, 17], dtype=INT)
        outputs = []
        for arrivals, start in ((a, initial), (a - 2, initial + 5), (1 - a, initial + 11)):
            trace = []
            for step in arrivals.T:
                start = (start + step).clamp_min(0)
                trace.append(start)
            outputs.append(torch.stack(trace, 1))
        return case((a, initial), *outputs)
    if name in ("backlog", "bounded_queue"):
        arrivals = torch.randint(-5, 6, (5, 257), dtype=INT)
        capacity = torch.tensor([0, 1, 3, 9, 35], dtype=INT)
        initial = capacity // 2
        state = initial.long()
        trace = []
        for a in arrivals.T:
            state = (state + a).clamp_min(0)
            if name == "bounded_queue":
                state = torch.minimum(state, capacity)
            trace.append(state.int())
        args = (arrivals, initial)
        if name == "bounded_queue":
            args += (capacity,)
        return case(args, torch.stack(trace, 1))
    if name in ("linear_scan", "linear_attention_scan"):
        q, k, v = normal(2, 35, 4), normal(2, 35, 4), normal(2, 35, 3)
        initial = normal(2, 4, 3) if name == "linear_scan" else torch.zeros(2, 4, 3)
        state = initial.double()
        emitted = []
        for query, key, value in zip(q.unbind(1), k.unbind(1), v.unbind(1)):
            state = state + key.double()[..., None] * value.double()[:, None]
            emitted.append((query.double()[:, None] @ state).squeeze(1))
        args = (q, k, v, initial) if name == "linear_scan" else (q, k, v)
        return case(args, torch.stack(emitted, 1).float(), state.float())
    if name == "chunk_state":
        x, b, dt, a = normal(2, 5, 3), normal(2, 5, 4), normal(2, 5), normal(2, 5)
        return case(
            (x, b, dt, a),
            torch.einsum("ctp,ctn,ct->cpn", x, b, dt * (a[:, -1:] - a).exp()),
        )
    if name == "mamba_chunk_state":
        basis, x = normal(2, 6, 2, 5, dtype=BF), normal(2, 6, 4, 3, dtype=BF)
        dt, a = normal(2, 4, 2, 3), normal(2, 4, 2, 3)
        coeff = ((a[..., -1:] - a).clamp(max=0).exp() * dt).permute(0, 2, 3, 1)
        scaled = (
            basis.float().repeat_interleave(2, 2).reshape(2, 2, 3, 4, 5)
            * coeff[..., None]
        ).to(BF)
        return case(
            (basis, x, dt, a),
            torch.einsum(
                "bcshp,bcshn->bchpn", x.float().reshape(2, 2, 3, 4, 3), scaled.float()
            ),
        )
    if name == "causal_linear_attention":
        q, k, v = normal(2, 5, 3), normal(2, 5, 3), normal(2, 5, 4)
        states = (k[..., None] * v.unsqueeze(-2)).cumsum(1)
        return case((q, k, v), torch.einsum("btk,btkv->btv", q, states), states[:, -1])
    if name in ("gated_delta", "retention_recurrence"):
        q, k = normal(2, 5, 2, 3, dtype=BF), normal(2, 5, 2, 3, dtype=BF)
        heads = 4 if name == "gated_delta" else 2
        v = normal(2, 5, heads, 4, dtype=BF)
        state = torch.zeros(2, heads, 3, 4)
        outs = []
        gamma = torch.tensor([0.75, 0.5])
        gate, beta = normal(2, 5, heads, dtype=BF), normal(2, 5, heads, dtype=BF)
        for t in range(5):
            key = k[:, t].float().repeat_interleave(heads // 2, 1)
            query = q[:, t].float().repeat_interleave(heads // 2, 1)
            value = v[:, t].float()
            if name == "gated_delta":
                state *= gate[:, t, :, None, None].float().exp()
                value = (value - torch.einsum("bhk,bhkv->bhv", key, state)) * beta[
                    :, t, :, None
                ].float()
            else:
                state *= gamma[None, :, None, None]
            state += key[..., None] * value.unsqueeze(-2)
            outs.append(torch.einsum("bhk,bhkv->bhv", query, state) * 0.5)
        args = (
            (q, k, v, gate, beta, 0.5)
            if name == "gated_delta"
            else (q, k, v, gamma, 0.5)
        )
        return case(args, torch.stack(outs, 1).to(BF), state)
    if name == "selective_state_scan":
        x, d, g = normal(2, 7), normal(2, 7), normal(2, 7)
        states = []
        prev = torch.zeros(2)
        for xt, dt, gt in zip(x.T, d.T, g.T):
            prev = dt * prev + gt * xt
            states.append(prev)
        return case((x, d, g), torch.stack(states, 1))
    if name == "cholesky":
        a = normal(2, 5, 5)
        pd = a @ a.mT + torch.eye(5)
        return case((pd,), torch.linalg.cholesky(pd))
    if name in ("max_pool2d", "max_pool2d_with_indices", "pool_values", "pool_positions"):
        x = normal(2, 3, 9, 14, dtype=F16)
        x[0, 0].fill_(float("-inf"))
        x[1, 0].fill_(2.)
        value, pos = torch.nn.functional.max_pool2d(x, 3, stride=2, padding=1, return_indices=True)
        return case((x,), value, pos) if name in ("max_pool2d_with_indices", "pool_positions") else case((x,), value)
    if name == "causal_convolution_update":
        x, past = normal(2, 37, dtype=BF), normal(2, 37, 5, dtype=BF)
        weight, bias = normal(37, 5), normal(37)
        updated = torch.cat((past[..., 1:], x.unsqueeze(-1)), dim=-1)
        y = torch.nn.functional.silu((updated.float() * weight).sum(-1) + bias)
        return case((x, past, weight, bias), updated, y.to(BF))
    if name == "causal_convolution":
        x, w, b = (
            normal(2, 3, 7, dtype=F16),
            normal(3, 4, dtype=F16),
            normal(3, dtype=F16),
        )
        return case(
            (x, w, b),
            F.silu(
                F.conv1d(
                    F.pad(x.float(), (3, 0)), w[:, None].float(), b.float(), groups=3
                )
            ).half(),
        )


def ggml_case(q4):
    # Pack independently generated dense integer weights into GGML blocks.
    n, g = 3, 2
    x = normal(g, 256)
    signed_peak = x.gather(1, x.abs().argmax(1, True))
    scale = signed_peak / -127
    activations = (x / scale).round().clamp(-128, 127) * scale
    d = torch.tensor([[0.03125, 0.0625], [0.125, 0.25], [0.25, 0.0625]], dtype=F16)
    records = torch.zeros(n, g, 144 if q4 else 210, dtype=torch.uint8)
    codes = torch.randint(16 if q4 else 64, (n, g, 256), dtype=torch.uint8)
    if q4:
        dm = d * 0.5
        records[:, :, :2] = d.unsqueeze(-1).view(torch.uint8)
        records[:, :, 2:4] = dm.unsqueeze(-1).view(torch.uint8)
        # Encode distinct 6-bit subscales and minima, including their high bits.
        sc = torch.tensor([2, 8, 29, 49, 59, 18, 43, 37], dtype=torch.uint8)
        mn = torch.tensor([7, 12, 25, 32, 45, 59, 17, 35], dtype=torch.uint8)
        records[:, :, 4:8] = sc[:4] | ((sc[4:] >> 4) << 6)
        records[:, :, 8:12] = mn[:4] | ((mn[4:] >> 4) << 6)
        records[:, :, 12:16] = (sc[4:] & 15) | ((mn[4:] & 15) << 4)
        lanes = codes.reshape(n, g, 4, 2, 32)
        records[:, :, 16:] = (lanes[:, :, :, 0] | (lanes[:, :, :, 1] << 4)).flatten(2)
        weight = (
            d.float()[..., None] * sc.repeat_interleave(32).float() * codes.float()
            - dm.float()[..., None] * mn.repeat_interleave(32).float()
        )
    else:
        lanes = codes.reshape(n, g, 2, 4, 32)
        low = (lanes[:, :, :, :2] & 15) | ((lanes[:, :, :, 2:] & 15) << 4)
        records[:, :, :128] = low.flatten(2)
        high = lanes >> 4
        records[:, :, 128:192] = (
            high[:, :, :, 0]
            | (high[:, :, :, 1] << 2)
            | (high[:, :, :, 2] << 4)
            | (high[:, :, :, 3] << 6)
        ).flatten(2)
        ss = torch.randint(-7, 8, (n, g, 16), dtype=torch.int8)
        records[:, :, 192:208] = ss.view(torch.uint8)
        records[:, :, 208:] = d.unsqueeze(-1).view(torch.uint8)
        weight = (
            d.float()[..., None] * ss.repeat_interleave(16, -1) * (codes.float() - 32)
        )
    return case(
        (records, x), (weight.double() * activations.double()).sum((1, 2)).float()
    )


def pack_nibbles(codes, order):
    lanes = codes.reshape(*codes.shape[:-1], -1, 8)
    return (lanes.long() << (order * 4)).sum(-1).int().contiguous()


def quant_case(name, dtype):
    if name == "weight_only_int4_matmul":
        x, scales = normal(3, 16, dtype=F16), normal(4, 7, dtype=F16)
        codes = torch.randint(-8, 8, (16, 7), dtype=INT)
        packed = sum((codes[i::8] & 15) << (4*i) for i in range(8))
        w = codes.float() * scales.float().repeat_interleave(4, 0)
        return case((x, packed, scales, 4), (x.float() @ w).half())
    if name == "w4a8_packed_matmul":
        x = torch.randint(-128, 128, (3, 18), dtype=torch.int8)
        w = torch.randint(-8, 8, (7, 18), dtype=INT)
        packed = ((w[:, ::2] & 15) | ((w[:, 1::2] & 15) << 4)).byte()
        return case((x, packed), w @ x.int().T)
    if name == "bitnet_int2_matmul":
        x = torch.randint(-8, 8, (3, 32), dtype=torch.int8)
        codes = torch.randint(0, 4, (7, 2, 4, 4), dtype=INT)
        packed = sum(codes[:, :, i] << (2*i) for i in range(4)).flatten(1).byte()
        return case((x, packed), x.int() @ codes.flatten(1).T)
    if name == "quantized_gemm":
        x, w = normal(3, 9, dtype=F16), normal(9, 7, dtype=F16)
        bias, residual, scale = normal(7), normal(3, 7, dtype=F16), torch.linspace(.001, .05, 7)
        y = (x.float() @ w.float() + bias).relu() + residual.float()
        return case((x, w, bias, residual, scale), (y / scale).clamp(-128, 127).to(torch.int8))
    if name == "groupwise_e4m3":
        x = normal(4, 29, dtype=BF)
        x[0].zero_()
        x[1, :8] = torch.tensor([-448., 0., -.0, 2.**-10, 2.**-9, 2.**-6, 1.0625, 1.1875])
        scales = torch.stack([a.abs().amax(1) for a in x.float().split(8, 1)], 1).clamp_min(1.e-12) / 448.
        expected = (x.float() / scales.repeat_interleave(8, 1)[:, :29]).clamp(-448., 448.)
        return case((x, torch.zeros_like(scales), 1.e-12, 8), expected.to(torch.float8_e4m3fn), scales)
    if name in ("scaled_fp8_splitk_matmul", "scaled_fp8_splitk_atomic"):
        a = normal(3, 2, 4, 16).to(torch.float8_e4m3fn)
        b = normal(2, 4, 16, 5).to(torch.float8_e4m3fn)
        base = normal(3, 5, dtype=F16)
        out = base.clone()
        partial = torch.einsum("misk,iskn->smn", a.float(), b.float())
        for part in partial:
            out.add_((part * .5 * .75).half())
        return case((a, b, base, .5, .75), out)
    if name == "fp8_mqa_logits":
        q, k = normal(3, 4, 16).to(torch.float8_e4m3fn), normal(7, 16).to(torch.float8_e4m3fn)
        scale, mix = normal(7), normal(3, 4)
        lo, hi = ints([1, 0, 3]), ints([6, 2, 3])
        scores = (q.float() @ k.float().T).relu()
        logits = (scores * mix[..., None]).sum(1) * scale
        keys = torch.arange(7)
        valid = (lo[:, None] <= keys) & (keys < hi[:, None])
        return case((q, k, scale, mix, lo, hi), logits.masked_fill(~valid, -torch.inf))
    if name in ("q4_projection", "q6k_gemv"):
        return ggml_case(name == "q4_projection")
    if name in ("awq_int4_gemm", "gptq_int4_gemm"):
        x = normal(3, 16, dtype=F16)
        scales = normal(2, 16, dtype=F16)
        weights = torch.randint(0, 16, (16, 16))
        zero = torch.randint(1, 15, (2, 16))
        lanes = torch.arange(8)
        awq = name.startswith("awq")
        groups = torch.arange(16) // 8 if awq else torch.arange(16) % 2
        order = torch.tensor([0, 4, 1, 5, 2, 6, 3, 7]) if awq else lanes
        w = (
            pack_nibbles(weights, order)
            if awq
            else pack_nibbles(weights.T, lanes).T.contiguous()
        )
        z = pack_nibbles(zero if awq else zero - 1, order)
        rhs = ((weights - zero[groups]).float() * scales[groups].float()).half()
        inputs = (x, w, scales, z) if awq else (x, w, scales, z, groups.int())
        return case(inputs, (x.float() @ rhs.float()).half())
    if name in ("fp8_gemm", "mxfp4_gemm"):
        sa = torch.randint(125, 130, (3, 2), dtype=torch.uint8)
        sb = torch.randint(125, 130, (2, 4), dtype=torch.uint8)
        if name == "fp8_gemm":
            a = normal(3, 2, 32).to(torch.float8_e4m3fn)
            b = normal(2, 32, 4).to(torch.float8_e4m3fn)
            da, db = a.float(), b.float()
        else:
            lut = torch.tensor([0, 0.5, 1, 1.5, 2, 3, 4, 6])
            lut = torch.cat((lut, -lut))
            left = torch.randint(16, (3, 2, 32), dtype=torch.uint8)
            right = torch.randint(16, (2, 32, 4), dtype=torch.uint8)
            a = left[..., ::2] | (left[..., 1::2] << 4)
            b = right[:, ::2] | (right[:, 1::2] << 4)
            da, db = lut[left.long()], lut[right.long()]
        da = da * torch.exp2(sa.float() - 127)[..., None]
        db = db * torch.exp2(sb.float() - 127)[:, None, :]
        return case((a, sa, b, sb, 32), torch.einsum("mgk,gkn->mn", da, db))


def _q8_encode(x, *, prefer_negative=False):
    """Encode the portable Q8 record used by examples.quantization.records."""
    peak, position = x.abs().max(-1)
    signed_peak = x.gather(-1, position[..., None]).squeeze(-1)
    if prefer_negative:
        signed_peak = torch.where(x.amin(-1) == -peak, -peak, signed_peak)
    inv = torch.where(peak > 0, torch.tensor(-127.0) / signed_peak,
                      torch.zeros_like(peak))
    scale = torch.where(peak > 0, torch.tensor(1.0) / inv,
                        torch.zeros_like(inv))
    codes = torch.round(x * inv[..., None]).clamp(-128, 127).to(torch.int32)
    sums = codes.reshape(*codes.shape[:-1], 16, 16).sum(-1)
    out = torch.zeros((*x.shape[:-1], 292), dtype=torch.uint8)
    bits = scale.contiguous().view(torch.uint8).reshape(*x.shape[:-1], 4)
    out[..., :4] = bits
    out[..., 4:260] = codes.to(torch.int8).view(torch.uint8)
    out[..., 260:292:2] = (sums & 255).to(torch.uint8)
    out[..., 261:292:2] = ((sums >> 8) & 255).to(torch.uint8)
    return out, scale, codes, sums


def _q4_records(n=2, g=2):
    """Build nontrivial Q4_K records and their decoded dense weights."""
    d = torch.tensor([[0.03125, 0.0625]], dtype=F16).expand(n, g)
    dm = d * 0.5
    sc = torch.tensor([2, 8, 29, 49, 59, 18, 43, 37], dtype=torch.uint8).view(1, 1, 8).expand(n, g, 8)
    mn = torch.tensor([7, 12, 25, 32, 45, 59, 17, 35], dtype=torch.uint8).view(1, 1, 8).expand(n, g, 8)
    codes = torch.arange(n * g * 256, dtype=torch.uint8).reshape(n, g, 256) % 16
    records = torch.zeros(n, g, 144, dtype=torch.uint8)
    records[:, :, :2] = d.unsqueeze(-1).view(torch.uint8)
    records[:, :, 2:4] = dm.unsqueeze(-1).view(torch.uint8)
    records[:, :, 4:8] = sc[:, :, :4] | ((sc[:, :, 4:] >> 4) << 6)
    records[:, :, 8:12] = mn[:, :, :4] | ((mn[:, :, 4:] >> 4) << 6)
    records[:, :, 12:16] = (sc[:, :, 4:] & 15) | ((mn[:, :, 4:] & 15) << 4)
    lanes = codes.reshape(n, g, 4, 2, 32)
    records[:, :, 16:] = (lanes[:, :, :, 0] | (lanes[:, :, :, 1] << 4)).flatten(2)
    block_codes = codes.reshape(n, g, 8, 32).float()
    weight = d.float()[..., None, None] * sc.float()[..., None] * block_codes
    weight -= dm.float()[..., None, None] * mn.float()[..., None] * torch.ones_like(weight)
    return records, weight.reshape(n, g, 256)


def new_example_case(name, dtype):
    rng = torch.Generator().manual_seed(370)
    if name in ("online_grouped_causal", "online_attention", "attention_statistics",
                "attention_entropy", "attention_power", "interval_mass"):
        q = (torch.randn(1, 2, 5, 8, generator=rng) * 0.25).half()
        k = (torch.randn(1, 2, 7, 8, generator=rng) * 0.25).half()
        v = (torch.randn(1, 2, 7, 4, generator=rng) * 0.25).half()
        scale = 1 / math.sqrt(8)
        score = q.float() @ k.float().transpose(-1, -2) * scale
        rows = torch.arange(5)[None, None, :, None]
        keys = torch.arange(7)[None, None, None, :]
        mask = keys <= rows
        score = score.masked_fill(~mask, -torch.inf)
        weights = torch.softmax(score, dim=-1)
        out = (weights @ v.float()).half()
        if name in ("online_attention", "online_grouped_causal"):
            return case((q, k, v, scale), out)
        z = weights.sum(-1)
        centered = score - score.amax(-1, keepdim=True)
        entropy = -(weights * torch.log(weights.clamp_min(torch.finfo(torch.float32).tiny))).sum(-1)
        pair = (weights * weights).sum(-1)
        if name == "attention_entropy":
            return case((q, k, v, scale, False), out, entropy)
        if name == "attention_power":
            return case((q, k, v, scale, False), out, pair)
        triple = (weights * weights * weights).sum(-1)
        if name == "interval_mass":
            return case((q, k, v, scale, 1, 4, False), out, entropy, pair, triple,
                        weights[..., 1:4].sum(-1))
        return case((q, k, v, scale, False), out, entropy, pair, triple)
    if name == "row_entropy":
        x = torch.randn(5, 9, generator=rng) * 0.25
        p = torch.softmax(x, -1)
        return case((x,), -(p * torch.log(p)).sum(-1))
    if name == "shifted_exp_sum":
        x = torch.randn(5, 9, generator=rng) * 0.25
        peak = x.amax(-1)
        return case((x, peak), torch.exp(x - peak[:, None]).sum(-1))
    if name == "shifted_exp_and_mass":
        x = torch.randn(5, 257, generator=rng) * 0.25
        values = torch.exp(x - 1.25)
        return case((x, 1.25), values, values.sum(-1))
    if name in ("q4_dequantize", "decode_rows"):
        records, weight = _q4_records()
        return case((records,), weight)
    if name == "linear":
        x, w = torch.randn(4, 7, generator=rng), torch.randn(6, 7, generator=rng)
        return case((x, w), x @ w.T)
    if name == "rms_norm_unweighted":
        x = torch.randn(5, 9, generator=rng)
        return case((x, 1 / 9, 1e-5), x * torch.rsqrt(x.square().mean(-1, keepdim=True) + 1e-5))
    if name in ("q8_quantize", "q4_projection_batched", "q4_dot", "encode_blocks",
                "encode_extrema", "encode_rows", "record_product", "project_rows"):
        records, weight = _q4_records()
        x = torch.randn(3, 2, 256, generator=rng) * 0.1
        if name in ("encode_extrema", "encode_blocks", "encode_rows"):
            x[0, 0, 0] = 1
            x[0, 0, -1] = -1
            x[1, 0] = 0
        encoded, scale, codes, sums = _q8_encode(x, prefer_negative=name == "encode_extrema")
        if name in ("q8_quantize", "encode_blocks", "encode_extrema"):
            return case((x[:, 0, :],), encoded[:, 0, :])
        if name == "encode_rows":
            return case((x,), encoded)
        if name in ("q4_projection_batched", "record_product", "project_rows"):
            dense = codes.float() * scale[..., None]
            out = torch.einsum("m g k, n g k -> m n", dense, weight)
            return case((records, encoded if name == "record_product" else x), out)
        dense = codes[0].float() * scale[0, :, None]
        return case((records, encoded[0]), torch.einsum("g k, n g k -> n", dense, weight))


def algebra_case(name, dtype):
    if name == "state_passing":
        update = normal(2, 7, 3, 17, dtype=dtype)
        decay = -normal(2, 3, 7).abs()
        initial = normal(2, 3, 17)
        state, incoming = initial.double(), []
        for t in range(update.size(1)):
            incoming.append(state.float())
            state = state * decay[:, :, t].double().exp()[..., None] + update[:, t].double()
        return case((update, decay, initial), torch.stack(incoming, 1), state.float())
    if name in ("online_attention_f32", "natural_attention_fold"):
        q, k, v = normal(2, 7, 8), normal(2, 11, 8), normal(2, 11, 5)
        scale = 8 ** -0.5
        return case((q, k, v, scale), F.scaled_dot_product_attention(
            q.double(), k.double(), v.double(), is_causal=True, scale=scale).float())
    if name == "lower_triangular_solve":
        a = normal(2, 7, 7, dtype=dtype).tril(-1) * 0.125 + torch.eye(7, dtype=dtype)
        rhs = normal(2, 7, dtype=dtype)
        answer = torch.linalg.solve_triangular(a.double(), rhs.double()[..., None], upper=False)
        return case((a, rhs), answer[..., 0].to(dtype))
    if name == "integer_log2_floor":
        x = torch.tensor([1, 2, 3, 7, 8, 15, 31, 32, 2**30 - 1, 2**30], dtype=INT)
        return case((x,), torch.tensor([int(i).bit_length() - 1 for i in x], dtype=INT))
    if name == "paired_sum_product":
        x, y = normal(19), normal(19)
        return case((x, y), x + y + x * y)
    if name == "gelu_tanh":
        x = normal(3, 29, dtype=dtype)
        return case((x,), F.gelu(x.float(), approximate="tanh").to(dtype))
    if name in ("silu_and_mul", "packed_swiglu", "swiglu_forward_helper", "swiglu_backward"):
        x, y = normal(5, 19, dtype=BF), normal(5, 19, dtype=BF)
        if name == "swiglu_backward":
            upstream = normal(5, 19, dtype=BF)
            a, b = x.float().requires_grad_(), y.float().requires_grad_()
            grads = torch.autograd.grad(F.silu(a) * b, (a, b), upstream.float())
            return case((upstream, x, y), *(g.to(BF) for g in grads))
        args = (x, y) if name == "swiglu_forward_helper" else (torch.cat((x, y), 1),)
        return case(args, (F.silu(x.float()) * y.float()).to(BF))
    if name == "addcmul":
        x = normal(2, 3, 17, dtype=BF)
        w, b = normal(2, 3, dtype=BF), normal(2, 3, dtype=BF)
        return case((x, w, b), b[..., None] + w[..., None] * x)
    if name in ("row_boolean_reduction", "alternating_signed_indices"):
        x = normal(3, 9)
        if name == "row_boolean_reduction":
            return case((x,), torch.full((3,), 3, dtype=INT))
        return case((x,), torch.tensor([[1], [-1], [1]], dtype=INT) * torch.arange(9, dtype=INT))
    if name == "shifted_row_copy":
        x = normal(5, 9)
        return case((x,), x.roll(-1, 0))
    if name == "grouped_query_head_add":
        q, k = normal(12, 9, dtype=dtype), normal(3, 9, dtype=dtype)
        return case((q, k), q + k.repeat_interleave(4, 0))
    if name in ("matrix_transpose_product_domains", "matrix_transpose_scalar_domains", "transpose_axes"):
        x = normal(7, 11, dtype=dtype)
        return case((x,), x.T)
    if name == "roll_forward":
        x = normal(19, dtype=dtype)
        return case((x, 4096), x.roll(-4096))
    if name in ("embedding_i32", "scalar_table_lookup"):
        table = normal(11, 9)
        labels = torch.tensor([2, 0, 10, 2, 7], dtype=INT)
        return case((table, labels) if name == "embedding_i32" else (labels, table), table[labels])
    if name in ("row_logsumexp", "stable_softmax_online", "streamed_online_softmax",
                "streamed_online_softmax_inline", "streamed_online_softmax_f16"):
        x = normal(5, 129, dtype=dtype)
        values = x.double()
        result = values.logsumexp(-1) if name == "row_logsumexp" else values.softmax(-1)
        return case((x,), result.to(dtype))
    if name == "softmax_backward":
        x, upstream = normal(3, 17).requires_grad_(), normal(3, 17)
        p = x.softmax(-1)
        return case((p.detach(), upstream), torch.autograd.grad(p, x, upstream)[0])
    if name == "vector_dot":
        a, b = normal(19), normal(19)
        return case((a, b), torch.dot(a, b).reshape(1))
    if name == "vector_matrix":
        a, b = normal(11), normal(11, 7)
        return case((a, b), a @ b)
    if name == "matrix_vector":
        a, b = normal(5, 11), normal(11)
        return case((a, b), a @ b)
    if name == "vector_outer":
        a, b = normal(7), normal(5)
        return case((a, b), torch.outer(a, b))
    if name == "gated_dual_gemm":
        x = normal(7, 11, dtype=F16)
        gate, value = normal(11, 5, dtype=F16), normal(11, 5, dtype=F16)
        return case((x, gate, value), ((x.float() @ gate.float()).relu() * (x.float() @ value.float())).to(F16))
    if name in ("batched_gemm_nt", "batched_gemm_tn", "batched_gemm_tt"):
        a, b = normal(3, 7, 11, dtype=BF), normal(3, 11, 5, dtype=BF)
        left = a.mT.contiguous() if name[-2] == "t" else a
        right = b.mT.contiguous() if name[-1] == "t" else b
        return case((left, right), (a.float() @ b.float()).to(BF))


@lru_cache(maxsize=None)
def navigation_case(name, dtype):
    if name in ("adam_moments", "adam_parameter", "adamw_split"):
        g, p, m, v = normal(19), normal(19), normal(19), torch.rand(19) + .1
        first, second = m.lerp(g, .1), v.lerp(g.square(), .001)
        if name == "adam_moments":
            return case((g, m, v, .9, .999), first, second)
        change = (.001, 10., 1000., 1.e-8, .01)
        expected = p * (1. - .001 * .01) - .001 * first * 10 / ((second * 1000).sqrt() + 1.e-8)
        if name == "adam_parameter":
            return case((p, first, second, *change), expected)
        return case((g, p, m, v, .001, .9, .999, *change[1:]), expected, first, second)
    if name == "cholesky_right_looking":
        f = normal(3, 5, 5)
        a = f @ f.mT + 5 * torch.eye(5)
        return case((a,), torch.linalg.cholesky(a))
    if name == "householder_qr":
        a = normal(3, 9, 5)
        a[1].zero_()
        return case((a,), *torch.geqrf(a))
    if name == "claim_zero_slots":
        initial = ints([0, 2, 0, -3, 1])
        return case((initial,), torch.where(initial == 0, 1, initial), initial)
    if name == "embedding_backward_atomic":
        ids = ints([3, 2, 1, 1, 3, 0, 1])
        src, base = normal(7, 37), normal(5, 37)
        return case((ids, src, base), base.index_add(0, ids, src))
    if name == "count_route_pairs":
        ids, base = ints([[3, 2], [3, 2], [2, 1]]), ints([2, 3, 5, 7, 11])
        return case((ids, base), base + ids.flatten().bincount(minlength=5).int())
    if name == "scaled_index_add_unique":
        initial, source, scaling = (normal(*shape, dtype=F16) for shape in
                                    ((7, 2, 13), (3, 2, 13), (13,)))
        ids = torch.tensor([5, 0, 2], dtype=torch.int64)
        expected = initial.float().index_add(0, ids, source.float() * scaling.float(), alpha=.5)
        return case((initial, ids, source, scaling, .5), expected.half())
    if name == "rotary_embedding":
        x = normal(2, 13, 3, 10, dtype=BF)
        a = normal(13, 5)
        y = torch.complex(*x.float().chunk(2, -1)) * torch.polar(torch.ones_like(a), a)[:, None]
        return case((x, a.cos(), a.sin()), torch.cat((y.real, y.imag), -1).to(BF))
    if name in ("geglu_tanh", "packed_geglu"):
        x = normal(15, 22, dtype=F16)
        up, gate = x.float().chunk(2, -1)
        return case((x,), (up * F.gelu(gate, approximate="tanh")).half())
    if name == "kmeans_assign":
        x, y = normal(17, 7, dtype=F16), normal(5, 7, dtype=F16)
        y[1] = y[0]
        d, c = ((x[:, None].float() - y.float()) ** 2).sum(-1).min(1)
        return case((x, y), c.int(), d)
    if name == "sorted_nucleus_cutoff":
        p = torch.tensor([[.5, .25, .25], [.4, .3, .3], [.25, .25, .125]])
        c = p.cumsum(1)
        return case((p, .75), c, (c < .75).sum(dim=1, dtype=INT) + 1)
    if name == "bitonic_sort_rows":
        x = normal(4, 16)
        return case((x,), x.sort(-1).values)
    if name in {"_spmm", "csr_spmm"}:
        offsets, cols, values = ints([0, 2, 2, 5]), ints([1, 2, 0, 2, 2]), normal(5)
        x = normal(3, 7)
        y = torch.zeros(3, 7)
        y.index_add_(0, ints([0, 0, 2, 2, 2]), x[cols] * values[:, None])
        return case((offsets, cols, values, x), y)
    if name == "head_projection":
        x, w = normal(2, 7, 3, 11, dtype=F16), normal(3, 5, 11, dtype=F16)
        return case((x, w), torch.einsum("bqhi,hoi->bqho", x.float(), w.float()).half())
    if name in {"viterbi_decode", "_best_paths", "_trace_paths"}:
        emission, trans = normal(3, 7, 5), normal(5, 5)
        state = emission[:, 0]
        history = torch.zeros_like(emission, dtype=INT)
        for t in range(1, 7):
            state, index = (state[:, :, None] + trans).max(1)
            history[:, t] = index
            state = state + emission[:, t]
        best, last = state.max(-1)
        history[:, 0] = last[:, None]
        path = torch.zeros(3, 7, dtype=INT)
        path[:, 6] = last
        for t in range(6, 0, -1):
            path[:, t - 1] = history[torch.arange(3), t, path[:, t]]
        if name == "_best_paths":
            return case((emission, trans), history, best)
        if name == "_trace_paths":
            return case((history,), path)
        return case((emission, trans), path, best)
    if name == "smith_waterman_score":
        q = ints([[3, 4, 2, 1], [0, 0, 0, 0], [1, 2, 3, 4]])
        r = ints([[3, 2, 1], [1, 1, 1], [1, 2, 3]])
        return case((q, r), ints([5, 0, 6]))


def contraction_case(name, dtype):
    if name in ("linear_attention_forward", "linear_attention_backward"):
        q, k, v, g = [torch.randint(-4, 5, (2, 7, 2, d)).half()/8 for d in (4,4,3,3)]
        a, b, c = [x.transpose(1, 2).double().requires_grad_() for x in (q, k, v)]
        out = (((a @ b.mT) * .5).tril() @ c).transpose(1, 2)
        if name == "linear_attention_forward":
            return case((q,k,v,.5), out.float(), (b.mT @ c).float())
        grads = torch.autograd.grad(out, (a,b,c), g.double())
        return case((q,k,v,g,.5), *[x.transpose(1, 2).float() for x in grads])
    if name == "barrier_option_paths":
        args = (17, 8., 7., 8.5, .002, .06)
        y = torch.full((17,), 8.)
        for t in range(7):
            bits = torch.tensor([philox_reference(17, p*7+t) >= 2**31 for p in range(17)])
            y = torch.where(y >= 8.5, y, y * torch.exp(.002 + torch.where(bits, .06, -.06)))
        return case((*args, 7), torch.where(y >= 8.5, 0., (y-7).relu()))
    if name in ("residual_projection", "fuse_streams", "mhc_pre"):
        x, w, scale, base = normal(3,4,6,dtype=BF), normal(24,24), normal(3), normal(24)
        z = x.flatten(1).float()
        scores, squares = z @ w.bfloat16().float().T, z.square().sum(1)
        if name == "residual_projection":
            return case((x, w), scores, squares)
        factors = scale.repeat_interleave(torch.tensor([4,4,16]))
        z = scores * (squares[:,None]/24 + 1e-6).rsqrt() * factors + base
        matrix = z[:,8:].view(-1,4,4).softmax(-1) + 1e-6
        for i in range(10):
            if i:
                matrix = matrix / (matrix.sum(-1,True) + 1e-6)
            matrix = matrix / (matrix.sum(-2,True) + 1e-6)
        y = torch.einsum("bhd,bh->bd", x.float(), z[:,:4].sigmoid()+1e-6)
        args = (scores,squares,scale,base,x) if name == "fuse_streams" else (x,w,scale,base)
        return case(args, z[:,4:8].sigmoid(), matrix, y.bfloat16())
    if name == "block_sparse_matmul":
        a, b = normal(6,12,dtype=F16), normal(12,8,dtype=F16)
        mask = torch.randint(2, (2,2,3), dtype=torch.uint8)
        valid = mask.repeat_interleave(3,0).repeat_interleave(4,1).repeat_interleave(4,2)
        return case((a,b,mask), torch.einsum("ik,kj,ijk->ij",a.float(),b.float(),valid.float()).half())
    if name == "sparse_2to4_gemm":
        a, b = normal(5,16,dtype=F16), normal(32,7,dtype=F16)
        pos = torch.rand(5,8,4).argsort(-1)[:,:,:2].sort(-1).values
        meta = ((pos[:,:,0] + pos[:,:,1]*4).view(5,2,4) << (torch.arange(4)*4)).sum(-1).short()
        dense = torch.zeros(5,8,4).scatter_(2, pos, a.float().view(5,8,2))
        return case((a,meta,b), dense.flatten(1) @ b.float())
    if name == "conv2d_nhwc":
        x, w = normal(2,5,6,4,dtype=F16), normal(3,3,4,7,dtype=F16)
        y = torch.nn.functional.conv2d(x.movedim(-1,1).float(), w.permute(3,2,0,1).float(), padding=1)
        return case((x,w), y.movedim(1,-1).half())
    if name == "deepgemm_fp8_2xacc":
        a, b = [normal(n,2,8).to(torch.float8_e4m3fn) for n in (3,16)]
        sa, sb = normal(3,2), normal(2,2)
        y = (a.float()*sa[:,:,None]).flatten(1) @ (b.float()*sb.repeat_interleave(8,0)[:,:,None]).flatten(1).T
        return case((a,b,sa,sb), y.bfloat16())
    if name == "dequant_bf16_fp4_matmul":
        x, p = normal(3,32,dtype=BF), torch.randint(256,(7,16),dtype=torch.uint8)
        w = p[:,::2].int()*256+p[:,1::2].int()
        bits = [((w << n) & 0x81c0) for n in (0,3,6)]
        bits.append(((w<<1)&0x8000) | ((w>>3)&384) | ((w>>7)&64))
        values = torch.stack(bits,-1).flatten(1).short().view(BF).double() * 2.**126
        return case((x,p), (x.double() @ values.T).bfloat16())


def training_case(name, dtype):
    if name.startswith("adafactor"):
        g, p = normal(4,7), normal(4,7)
        rows, cols, mean = torch.rand(4), torch.rand(7), torch.zeros(1)
        r = rows.lerp(g.square().mean(1), .25)
        c = cols.lerp(g.square().mean(0), .25)
        avg = r.mean().reshape(1)
        result = p - .01 * g / (r[:,None]*c/avg + 1e-6).sqrt()
        if name == "adafactor_rows":
            return case((g,rows,mean,.75), r, avg)
        if name == "adafactor_columns":
            return case((g,cols,.75), c)
        if name.startswith("adafactor_apply"):
            return case((g,r,c,avg,p,.01,1e-6), result)
        return case((g,p,rows,cols,mean,.75,.01,1e-6), result,r,c,avg)
    if name in ("causal_filter_partials", "causal_filter_merge", "causal_conv1d_backward"):
        x, w, dy = normal(2,3,11,dtype=F16), normal(3,4,dtype=F16), normal(2,3,11,dtype=F16)
        z = x.float().requires_grad_()
        filters = w.float().expand(2,3,4).clone().requires_grad_()
        padded = torch.nn.functional.pad(z, (3,0))
        values = (padded.unfold(2,4,1)*filters[:,:,None,:]).sum(-1)
        dx, dw = torch.autograd.grad(values, (z,filters), dy.float())
        db = dy.float().sum(-1)
        if name == "causal_filter_partials":
            return case((x,w,dy),dx.half(),dw,db)
        if name == "causal_filter_merge":
            return case((dw.contiguous(),db),dw.sum(0),db.sum(0))
        return case((x,w,dy),dx.half(),dw.sum(0),db.sum(0))
    if name == "group_norm_silu_backward":
        x, dy = normal(3,6,5,dtype=BF), normal(3,6,5,dtype=BF)
        vals = x.float().view(3,2,15)
        mean, inv = vals.mean(2), (vals.var(2,unbiased=False)+1e-5).rsqrt()
        z, w, b = [t.requires_grad_() for t in (x.float(),normal(6),normal(6))]
        out = torch.nn.functional.silu(torch.nn.functional.group_norm(z,2,w,b))
        dx, dw, db = torch.autograd.grad(out,(z,w,b),dy.float())
        dw0, db0 = normal(6),normal(6)
        return case((x,dy,w.detach(),b.detach(),mean,inv,dw0,db0,1./15),dx.bfloat16(),dw+dw0,db+db0)
    if name == "moe_expert_ffn":
        x, up, down = normal(4,6,dtype=F16), normal(3,6,5,dtype=F16), normal(3,5,6,dtype=F16)
        weights, y = torch.rand(6), normal(4,6)
        offsets, ids, tokens = ints([0,2,3,6]), ints([5,0,1,2,4,3]), ints([0,1,2,3,0,1])
        expected = y.clone()
        for j in range(3):
            for i in ids[offsets[j]:offsets[j+1]]:
                z = (x[tokens[i]].float() @ up[j].float()).relu().half()
                expected[tokens[i]] += weights[i]*(z.float() @ down[j].float())
        return case((x,offsets,ids,tokens,weights,up,down,y), expected)


def narrowing_case(name, dtype):
    if name == "fp8_e5m2_matmul":
        a,b = normal(5,16).to(torch.float8_e5m2), normal(7,16).to(torch.float8_e5m2)
        return case((a,b), (a.float() @ b.float().T).to(a.dtype))
    if name == "nvfp4_quantize":
        x = normal(128,64,dtype=BF)
        x[0,:16] = torch.tensor([.25,.75,1.25,1.75,2.5,3.5,5.,6.,-.0,-.25,-.75,-1.25,-1.75,-2.5,-3.5,-5.])
        groups = x.float().view(128,4,16)
        s = (groups.abs().amax(2)/6).to(torch.float8_e4m3fn)
        values = groups * s.float().reciprocal()[...,None]
        grid = torch.tensor([0.,.5,1.,1.5,2.,3.,4.,6.])
        error = (values.abs()[...,None]-grid).abs()
        low, high = error.argmin(-1), 7-error.flip(-1).argmin(-1)
        codes = (torch.where(low%2 == 0, low, high) | (values.signbit().int()<<3)).view(128,32,2)
        packed = (codes[...,0]+codes[...,1]*16).byte()
        scales = s.view(torch.uint8).view(1,4,32,1,4).permute(0,3,2,1,4).contiguous()
        return case((x,torch.ones(1),torch.zeros_like(packed),torch.zeros_like(scales)),packed,scales)


def latent_gradient_case(name, dtype):
    if name not in ("sparse_gradient_delta","sparse_gradient_main","sparse_gradient_store","sparse_mla_backward"):
        return
    q,kv,dy = [normal(*s,dtype=BF) for s in ((1,4,4,6),(1,5,2,6),(1,4,4,3))]
    selected = ints([[0,5,5],[1,0,1],[0,2,-1],[1,2,3]]).view(1,4,1,3).expand(1,4,2,3).contiguous()
    logs, out = torch.empty(1,4,4),torch.empty_like(dy)
    dq, dkv = torch.empty_like(q),torch.zeros_like(kv,dtype=F32)
    for t in range(4):
        for h in range(4):
            group = h//2
            idx = selected[0,t,group]
            pos = idx[(idx>=0)&(idx<=t)].long()
            k = kv[0,pos,group].float()
            query, grad = q[0,t,h].float(), dy[0,t,h].float()
            s = k @ query * .5
            p = s.softmax(-1)
            out[0,t,h] = p @ k[:,:3]
            logs[0,t,h] = s.logsumexp(-1)/math.log(2)
            ds = (p * ((k[:,:3] - out[0,t,h].float()) @ grad)*.5).bfloat16().float()
            dq[0,t,h] = ds @ k
            inc = torch.outer(ds,query)
            inc[:,:3] += torch.outer(p.bfloat16().float(),grad)
            dkv[0,:,group].index_add_(0,pos,inc)
    delta = (dy.float()*out.float()).sum(-1)
    if name == "sparse_gradient_delta":
        return case((out,dy),delta)
    if name == "sparse_gradient_store":
        return case((dkv,),dkv.bfloat16())
    if name == "sparse_gradient_main":
        return case((q,kv,dy,selected,logs,delta,torch.zeros_like(dkv),.5),dkv,dq)
    return case((q,kv,dy,selected,out,logs,.5),dq,dkv.bfloat16())


def panel_transfer_case(name, dtype):
    if name == "filter_bank":
        x, w = normal(2, 3, 37), normal(7, 3, 5)
        return case((x, w), F.conv1d(x, w, padding=2))
    if name == "image_features":
        x, w, b = normal(2, 3, 7, 11), normal(9, 3, 3, 3), normal(9)
        return case((x, w, b), F.conv2d(x, w, b, padding=1))
    if name in ("gram_residual", "cross_residual"):
        left = normal(37, 19)
        right = left if name == "gram_residual" else normal(43, 19)
        target = normal(len(left), len(right))
        args = (left, target) if right is left else (left, right, target)
        error = (left.double() @ right.double().T - target).abs().sum()
        return case(args, error.float().reshape(1))
    if name == "row_energy":
        x, w = normal(37, 19), normal(19, 47)
        return case((x, w), (x.double() @ w.double()).square().sum(1).float())
    if name == "lu_factor":
        # Construct the product from known triangular factors without
        # running or replicating the algorithm under test.
        lower = normal(17, 17).tril(-1) / 16 + torch.eye(17)
        upper = normal(17, 17).triu() / 16 + 2 * torch.eye(17)
        return case((lower @ upper,), lower.tril(-1) + upper)
    if name == "column_pivots":
        x = normal(37, 37)
        x[3:5, 2] = -10
        values, positions = torch.where(torch.ones_like(x).tril().bool(), x, torch.inf).min(0)
        return case((x,), values, positions)


def make_case(label):
    obj = OBJECTS[label]
    kernel = (
        next((s[1] for s in obj.steps if s[0] == "call"), None)
        if isinstance(obj, Program)
        else obj
    )
    first = formals(kernel)[0]
    dtype = {"i32": INT, "bf16": BF, "f16": F16}.get(first.get("dtype_default", first["dtype"]), F32)
    if label in VARIANT_DTYPES:
        dtype = VARIANT_DTYPES[label][1]
    with torch.random.fork_rng(devices=[]):
        torch.random.default_generator.manual_seed(370)
        for factory in (
            panel_transfer_case,
            latent_gradient_case,
            narrowing_case,
            training_case,
            contraction_case,
            navigation_case,
            new_example_case,
            algebra_case,
            row_case,
            norm_case,
            layout_case,
            context_case,
            attention_case,
            split_case,
            indexing_case,
            matrix_case,
            recurrence_case,
            delta_case,
            quant_case,
        ):
            result = factory(obj.name, dtype)
            if result is not None:
                return result
    raise AssertionError(f"missing corpus oracle for {label}")


@pytest.fixture(scope="module")
def corpus_compiler():
    with Compiler(resolve_compiler_library()) as compiler:
        compiler.configuration = compiler.describe()["configuration"]
        yield compiler


def test_inventory():
    assert sum(isinstance(x, I.Definition) for x in OBJECTS.values()) >= 111
    assert sum(isinstance(x, Program) for x in OBJECTS.values()) >= 23
    for label in OBJECTS:
        assert make_case(label).expected


def compile_bangc(compiler, kernel, values):
    signature = formals(kernel)
    dims, constants, facts = {}, {}, []
    aliases = {}
    for arg, value in zip(signature, values, strict=True):
        if arg.get("constexpr"):
            constants[arg["name"]] = value
        elif isinstance(value, torch.Tensor):
            group = aliases.setdefault(value.untyped_storage().data_ptr(), len(aliases))
            facts.append(dict(shape=list(value.shape), strides=list(value.stride()), alias_group=group))
            bind_view(arg, describe_dtype(value.dtype), value.shape, dims)
        elif isinstance(value, int) and not isinstance(value, bool):
            facts.append({"scalar": value})
        else:
            facts.append(None)
    options = dict(target_options("bangc"), arguments=facts)
    root = I.canonical_ir(kernel, dimensions=dims, **constants)
    from intentdsl.cache import compile_cached

    package, _, _ = compile_cached(compiler, root, "bangc", {"options": options}, {})
    artifact = json.loads(package)
    assert artifact["rows"] and "__mlu_global__" in artifact["source"]
    sdk = Path(os.environ.get("NEUWARE_HOME", "/usr/local/neuware"))
    cncc = (
        os.environ.get("INTENT_BANGC_CNCC") or shutil.which("cncc") or sdk / "bin/cncc"
    )
    binary = shutil.which(str(cncc))
    if binary:
        disk = compiler.runtime("kir", "cache.disk")
        stat = Path(binary).stat()
        # Object generation needs the SDK but does not need an MLU or torch_mlu.
        with tempfile.TemporaryDirectory() as tmp:
            src = Path(tmp, "kernel.mlu")
            src.write_text(artifact["source"])
            for row in artifact["rows"]:
                flags = [
                    f"-DINTENT_TILE_{key}={row[field]}"
                    for key, field in (
                        ("R", "rows"),
                        ("W", "width"),
                        ("P", "pitch"),
                        ("BYTES", "bytes"),
                    )
                ]
                command = [
                    binary, f"--neuware-path={sdk}", "--bang-mlu-arch=mtp_372",
                    "-std=c++14", "-O2", "-ffp-contract=" + artifact.get("fp_contract", "off"),
                    *flags, "-c",
                ]
                key = disk.cache_key([artifact["source"], command, stat.st_mtime_ns, stat.st_size])
                cache = disk.FileCacheManager(key, namespace="bangc-objects")
                if cache.get_file("kernel.o") is None:
                    obj = Path(tmp, "kernel.o")
                    subprocess.run([*command, src, "-o", obj], check=True)
                    cache.put(obj.read_bytes(), "kernel.o")


def execute(label, backend, compiler):
    obj = OBJECTS[label]
    spec = make_case(label)
    device = "cuda" if backend in ("triton", "cutile") else "cpu"
    if device == "cuda" and not torch.cuda.is_available():
        pytest.skip("requires CUDA")
    if backend == "mojo" and not shutil.which(os.getenv("INTENT_MOJO", "mojo")):
        pytest.skip("requires Mojo")
    if backend in ("rvv", "triton", "cutile"):
        require_backend(backend)
    args = tuple(
        x.to(device).clone() if isinstance(x, torch.Tensor) else x for x in spec.args
    )
    if isinstance(obj, Program):
        if backend == "bangc":
            values = obj.signature.bind(*args)
            values.apply_defaults()
            for kind, kernel, actual in obj.walk(
                values.arguments,
                lambda shape, dtype: torch.empty(shape, dtype=torch_dtype(dtype)),
            ):
                if kind == "call":
                    compile_bangc(compiler, kernel, actual)
            return
        actual = I.jit(obj, backend=backend)(*args)
        actual = actual if isinstance(actual, tuple) else (actual,)
    else:
        inputs, refs = iter(args), iter(spec.expected)
        values, supplied, actual = [], [], []
        for desc in formals(obj):
            direction = desc["direction"]
            if direction in ("InOut", "Out"):
                ref = next(refs)
            if direction == "Out":
                value = torch.full(
                    ref.shape,
                    float("nan") if ref.is_floating_point() else -17,
                    device=device,
                    dtype=ref.dtype,
                )
                supplied.append(value)
            else:
                value = next(inputs)
            values.append(value)
            if direction in ("InOut", "Out"):
                actual.append(value)
        assert list(inputs) == [] and list(refs) == []
        if backend == "bangc":
            compile_bangc(compiler, obj, values)
            return
        launch = I.jit(obj, backend=backend).prepare(*args, outputs=tuple(supplied))
        launch.execute()
    for i, (observed, expected) in enumerate(zip(actual, spec.expected, strict=True)):
        got = observed.cpu()
        if expected.dtype in (torch.float8_e4m3fn, torch.float8_e5m2):
            # Compare encoded bytes, including signed zero and ties to even.
            assert got.dtype == expected.dtype
            got, expected = got.view(torch.uint8), expected.view(torch.uint8)
        if (obj.name, i) in (("place_routes", 1), ("moe_alignment_into", 0), ("align_with_scratch", 0)):
            # Atomic tickets may permute tokens within a single expert.
            got = got.clone()
            flat = spec.args[0].flatten()
            offset = 0
            for n in flat.bincount(minlength=4).tolist():
                got[offset : offset + n] = got[offset : offset + n].sort().values
                offset += (n + 2) // 3 * 3
        tol = {F16: (0.002, 0.001), BF: (0.012, 0.004), F32: (3e-5, 2e-5)}.get(
            expected.dtype, (0, 0)
        )
        torch.testing.assert_close(got, expected, rtol=tol[0], atol=tol[1])


@pytest.mark.parametrize("label", ["attention", "attention_training._training_head"])
@pytest.mark.parametrize("kv_heads", [1, 2], ids=["grouped", "equal-heads"])
@pytest.mark.parametrize("backend", EXITS)
def test_dynamic_attention_condition(label, kv_heads, backend):
    # Public JIT specializes both head counts. Also exercise the boundary where
    # the shapes are known to the target but the KIR function type is dynamic.
    shapes = [(2, 2, 3, 4), (2, kv_heads, 5, 4), (2, kv_heads, 5, 3), (2, 2, 3, 3)]
    if label != "attention":
        shapes.append((2, 2, 3))
    stage = "cpu@formed" if backend in ("rvv", "mojo") else "block@formed"
    compile_package(OBJECTS[label], [*shapes, None], backend, through=stage)


@pytest.mark.parametrize("label", ["sliding_window_attention", "alibi_attention"])
def test_mojo_attention_replay(label):
    if not shutil.which(os.getenv("INTENT_MOJO", "mojo")):
        pytest.skip("requires Mojo")
    sliding = label == "sliding_window_attention"
    dtype = F16 if sliding else BF
    seq, depth = 32, 64
    q = torch.zeros((1, 4, seq, depth), dtype=dtype)
    k = torch.zeros((1, 1, seq, depth), dtype=dtype)
    positions = torch.arange(seq)
    if sliding:
        window = 4
        v = positions.to(dtype).view(1, 1, seq, 1).expand_as(k).contiguous()
        expected = (positions + (positions - window + 1).clamp_min(0)) / 2
        expected = expected.to(dtype).view(1, 1, seq, 1).expand_as(q)
        args = (q, k, v, 0.125, window)
    else:
        # A valid NaN score reaches every output column. The weight
        # exp(-91.5) is BF16 subnormal, whereas exp(-122) rounds to zero.
        q[0, 0, 1, 0] = torch.nan
        v = torch.ones_like(k)
        v[0, 0, 0, 0] = -torch.inf
        expected = torch.ones_like(q)
        expected[..., :4, 0] = -torch.inf
        expected[..., 4:, 0] = torch.nan
        expected[0, 0, 1] = torch.nan
        args = (q, k, v, torch.full((4,), 30.5), 0.125)
    actual = I.jit(OBJECTS[label], backend="mojo")(*args)
    if not sliding:
        # The BF16 dot may flush exp(-91.5) to zero, producing NaN at row 3.
        expected[..., 3, 0] = expected[..., 3, 0].masked_fill(
            actual[..., 3, 0].isnan(), torch.nan
        )
    torch.testing.assert_close(actual, expected, rtol=0, atol=0, equal_nan=True)


@pytest.mark.parametrize("backend", ["rvv", "triton", "cutile"])
@pytest.mark.parametrize("label", ["sliding_window_attention", "alibi_attention"])
def test_attention_masked_nonfinite_values(backend, label):
    device = "cpu" if backend == "rvv" else "cuda"
    if device == "cuda" and not torch.cuda.is_available():
        pytest.skip("requires CUDA")
    require_backend(backend)
    sliding = label == "sliding_window_attention"
    dtype = F16 if sliding else BF
    seq = 256 if sliding and backend == "rvv" else 259
    depth, window = 64, 17
    q = torch.zeros((1, 4, seq, depth), dtype=dtype, device=device)
    k = torch.zeros((1, 1, seq, depth), dtype=dtype, device=device)
    v = torch.ones_like(k)
    v[..., 0, 0] = -torch.inf
    v[..., -1, 1] = torch.nan
    v[..., -1, 2] = torch.inf
    extra = (0.125, window) if sliding else (torch.full((4,), 2., device=device), 0.125)
    actual = I.jit(OBJECTS[label], backend=backend)(q, k, v, *extra)
    # The final key lies in a skipped block for early query rows: 0 * Inf is NaN.
    assert actual[..., :-1, 2].isnan().all()
    assert actual[..., -1, 2].isposinf().all()
    assert actual[..., 1].isnan().all()
    assert actual[..., :window, 0].isneginf().all()
    assert actual[..., seq // 2:, 0].isnan().all()


@pytest.mark.parametrize("backend", EXITS)
@pytest.mark.parametrize("label", OBJECTS)
def test_full_corpus(label, backend, corpus_compiler):
    execute(label, backend, corpus_compiler)

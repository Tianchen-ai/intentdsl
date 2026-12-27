import pytest
import intentdsl as I
from producer_cases import centered_activation, residual_product

torch = pytest.importorskip("torch")
pytestmark = pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")


@pytest.mark.parametrize("target", ["triton", "cutile"])
@pytest.mark.parametrize("tuning", [False, {"budget": 4}])
def test_reused_product_follows_one_budget_and_explicit_output(target, tuning):
    if target == "cutile":
        pytest.importorskip("cuda.tile")
    run = I.jit(centered_activation, backend=target, tuning=tuning)
    for _ in range(2):
        a, w, b, scale = [torch.randint(-3, 4, shape, dtype=torch.float32, device="cuda")
                          for shape in ((64, 96), (256, 96), (256,), (64,))]
        out = torch.full((64, 256), -999., device="cuda")
        call = run.prepare(a, w, b, scale, outputs=(out,))
        call.compile()
        if tuning:
            call.tune()
            assert torch.all(out == -999.)
        call.execute()
        assert call.result() is out
        report = call.tuning_report()
        assert len(report["steps"]) == 2
        assert report["sharing"][0]["transform"] == "materialize-reused-product"
        if tuning:
            assert 1 <= len(report["schedule"]["entries"]) <= 4
        v = torch.relu(a @ w.T + b)
        assert torch.equal(out, (v - v.mean(1, keepdim=True)) * scale[:, None])


@pytest.mark.parametrize("target", ["triton", "cutile"])
def test_column_statistic_preserves_output_and_strict_policy(target):
    if target == "cutile":
        pytest.importorskip("cuda.tile")
    a = torch.randint(-2, 3, (64, 96), device="cuda", dtype=torch.float32)
    w = torch.randint(-2, 3, (96, 256), device="cuda", dtype=torch.float32)
    v = a @ w
    ref = v - v.mean(0, keepdim=True)
    run = I.jit(residual_product, backend=target, tuning=False)
    assert torch.equal(run(a, w), ref)
    for options in ({"program_fusion": False}, {"fpmath_mode": "strict"}):
        single = I.jit(residual_product, backend=target, tuning=False, **options)
        call = single.prepare(a, w)
        assert not getattr(call, "sharing", ())


@pytest.mark.parametrize("target", ["triton", "cutile"])
def test_private_whole_values_and_ordered_snapshots(target):
    from producer_cases import private_scale, private_snapshot
    if target == "cutile":
        pytest.importorskip("cuda.tile")
    for case, n in ((private_scale, 64), (private_snapshot, 32)):
        a, b = [torch.randint(-3, 4, (n, n), device="cuda", dtype=torch.float32) for _ in range(2)]
        y = I.jit(case, backend=target, tuning=False)(a, b)
        if case is private_scale:
            x, z = a.clone(), b.clone()
            x[:, :8] *= 2
            z[:, :8] *= .5
            reference = (x + x.sum(0)) @ z.T
        else:
            reference = (a + 1.) @ b
        assert torch.equal(y, reference)


@pytest.mark.parametrize("target", ["triton", "cutile"])
def test_terminal_weighted_matrix_uses_all_published_columns(target):
    from producer_cases import weighted_gram
    torch = pytest.importorskip("torch")
    if not torch.cuda.is_available():
        pytest.skip("CUDA required")
    if target == "cutile":
        pytest.importorskip("cuda.tile")
    a = ((torch.arange(16 * 32, device="cuda").reshape(16, 32) % 17) - 6).float() / 8
    left = a.double().square()
    weights = a.double().sum(0) * 0.125
    expected = (left * weights) @ left.T
    output = I.jit(weighted_gram, backend=target, tuning=False)(a)
    torch.testing.assert_close(output, expected.float(), rtol=1.e-6, atol=2.e-6)


@pytest.mark.parametrize("target", ["triton", "cutile"])
@pytest.mark.parametrize("with_weights", [False, True])
def test_parallel_table_product_preserves_binding_and_budget(target, with_weights):
    from producer_cases import formed_table_product, formed_table_gram
    if target == "cutile":
        pytest.importorskip("cuda.tile")
    x = torch.randint(-4, 5, (128, 96), dtype=torch.float32, device="cuda")
    w = torch.randint(-4, 5, (96, 64), dtype=torch.float32, device="cuda")
    kernel = formed_table_product if with_weights else formed_table_gram
    args = (x, w) if with_weights else (x,)
    expected = (2*x-0.25) @ w if with_weights else x.abs() @ x.abs().T
    out = torch.full_like(expected, float("nan"))
    run = I.jit(kernel, backend=target, tuning={"budget": 4})
    call = run.prepare(*args, outputs=(out,))
    call.compile()
    call.tune()
    assert out.isnan().all()
    call.execute()
    torch.testing.assert_close(out, expected, atol=0, rtol=0)
    report = call.tuning_report()
    assert report["sharing"][0]["transform"] == "materialize-parallel-input"
    assert len(report["steps"]) == 2 and 1 <= len(report["schedule"]["entries"]) <= 4

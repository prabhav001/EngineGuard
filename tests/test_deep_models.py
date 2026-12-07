import pytest

torch = pytest.importorskip("torch")

from engineguard.models.deep import ARCHITECTURES, build, n_params  # noqa: E402


@pytest.mark.parametrize("arch", sorted(ARCHITECTURES))
def test_forward_shape_and_backward(arch):
    model = build(arch, n_ch=6, length=20)
    x = torch.randn(3, 20, 6)
    out = model(x)
    assert out.shape == (3,)
    out.sum().backward()
    assert n_params(model) > 0


def test_dilated_glu_is_causal():
    torch.manual_seed(0)
    model = build("dilated_glu", n_ch=2, length=16).eval()
    x = torch.randn(1, 16, 2)
    y = x.clone()
    y[:, -1] += 5.0  # change only the newest reading
    h_x = model.blocks(model.inp(x.transpose(1, 2)))
    h_y = model.blocks(model.inp(y.transpose(1, 2)))
    assert torch.allclose(h_x[..., :-1], h_y[..., :-1])  # earlier outputs unaffected

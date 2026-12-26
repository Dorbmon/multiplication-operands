"""Two terms of the output change of one gated recurrent update."""
import torch
import torch.nn.functional as F


def split(y):
    q, k, v = y.split((2048, 2048, 4096), dim=-1)
    return q.unflatten(-1, (16, 128)), k.unflatten(-1, (16, 128)), v.unflatten(-1, (32, 128))


def read(y, state, beta, gamma):
    """The address used on the earlier state, and the update from the new value."""
    q, k, v = split(y.float())

    def unit(x):
        return (x * torch.rsqrt(x.square().sum(-1, keepdims=True) + 1e-6)).repeat_interleave(2, -2)

    q = unit(q) * (128**-.5)
    k = unit(k)
    coefficient = beta[..., None] * (q*k).sum(-1, keepdims=True)
    address = gamma[..., None] * (q - coefficient*k)
    memory = torch.einsum("bhi,bhij->bhj", address, state)
    return memory, coefficient*v, coefficient


def expand(x, weight, lag):
    """x ordered from earliest of four positions to latest. lag replaces position -2."""
    assert weight.shape == (8192, 1, 4) and x.shape[1:] == (8192, 4)
    terms = x.float()*weight[:, 0].float()
    terms[:, :, 2] = weight[:, 0, 2].float()*lag.float()
    return F.silu(terms.sum(-1))


def calculate(att, captured, backend):
    """The history runs through R. Only the E expression changes."""
    raw, modified = captured["convolved"]
    y = raw.transpose(1, 2)
    q, k, v = split(y[:, :-1])
    beta = captured["write"].sigmoid()
    log_decay = -att.A_log.float().exp() * F.softplus(captured["decay"].float() + att.dt_bias)
    _, state = backend.torch_chunk_gated_delta_rule(q, k, v, g=log_decay[:, :-1],
            beta=beta[:, :-1], output_final_state=True, use_qk_l2norm_in_kernel=True)
    assert state.dtype == torch.float32
    b = beta[:, -1].float()
    g = log_decay[:, -1].exp()
    x, lag = captured["raw"]
    assert att.conv1d.bias is None and att.activation == "silu"
    controls = (expand(x, att.conv1d.weight, x[:, :, -2]), expand(x, att.conv1d.weight, lag))
    results = {}
    diagnostics = {}

    def energy(z):
        return z.float().flatten(1).square().sum(1)

    for label, (y0, y1) in (("native", (raw[:, :, -1], modified)), ("explicit", controls)):
        m0, l0, c0 = read(y0, state, b, g)
        m1, l1, _ = read(y1, state, b, g)
        data = {"memory": m1-m0, "local": l1-l0, "total": (m1-m0)+(l1-l0),
                "value": c0 * (split(y1.float())[2]-split(y0.float())[2])}
        diagnostics[label+"_base_error"] = energy(captured["core"].float() - (m0+l0))
        for tag, z in data.items():
            key = label + "_" + tag
            results[key] = (captured["core"].float() + z).bfloat16()
            diagnostics[key] = energy(z)
    diagnostics["base"] = energy(captured["core"])
    diagnostics["conv"] = energy(modified.float() - raw[:, :, -1].float())
    diagnostics["conv_error"] = energy((controls[1]-controls[0]) -
                                        (modified.float()-raw[:, :, -1].float()))
    return results, diagnostics


def verify():
    """Compare the expression with a direct outer-product memory update on CPU."""
    rng = torch.Generator().manual_seed(119437)
    def random(*shape):
        return torch.randn(*shape, generator=rng)
    y = random(4, 8192)
    state = random(4, 32, 128, 128)
    beta = random(4, 32).sigmoid()
    gamma = random(4, 32).sigmoid()
    m, l, c = read(y, state, beta, gamma)
    q, k, v = split(y)
    def unit(x):
        return (x/torch.sqrt(1.e-6 + (x*x).sum(-1, keepdims=True))).repeat_interleave(2, 1)
    q = unit(q)
    k = unit(k)
    old = gamma[..., None, None]*state
    err = v-(old*k[..., None]).sum(-2)
    changed = old + beta[..., None, None]*k[..., None]*err[..., None, :]
    measured = (q[..., None]*changed).sum(-2)/(128**.5)
    torch.testing.assert_close(measured, m+l, rtol=1e-5, atol=2e-7)
    print("Maximum recurrence error", (measured-m-l).abs().max().item())
    x = random(4, 8192, 4)
    w = random(8192, 1, 4)
    new = random(4, 8192)
    z = expand(x, w, new)
    x[:, :, -2] = new
    prior = F.silu(F.conv1d(x, w, groups=8192)[:, :, -1])
    torch.testing.assert_close(z, prior, rtol=1e-5, atol=2e-6)
    print("Maximum convolution error", (z-prior).abs().max().item())


if __name__ == "__main__":
    verify()

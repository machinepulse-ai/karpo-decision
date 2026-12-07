"""The Gemma family's packed forward over block layouts against an unmodified Transformers forward with explicit masks
(Sieve-31B-v3's rule A, as its SegMask.dense builds them), on a tiny random Gemma 4 text model on CPU: hidden states
at the markers and gradients, bidirectional and causal, window boundaries (shared blocks one short of, at and one past
the window), one-block sequences beside branched ones. CPU tests run directly through the non-CUDA fallbacks in
``sliding_attention.attend`` and ``Packed._global``; ``varlen_reference`` is compared directly with the sliding
fallback here and with the real CUDA kernels in ``tests/gpu``."""

import types

import pytest
import torch
import torch.nn.functional as F

pytest.importorskip("transformers.models.gemma4")
from transformers.models.gemma4.configuration_gemma4 import Gemma4TextConfig  # noqa: E402
from transformers.models.gemma4.modeling_gemma4 import Gemma4TextModel  # noqa: E402

from karpo_decision.encoding import Encoded  # noqa: E402
from karpo_decision.families.gemma import packed as gp  # noqa: E402
from karpo_decision.families.gemma import sliding_attention  # noqa: E402
from karpo_decision.model.packed import pack  # noqa: E402

WINDOW = 8
TYPES = ["sliding_attention", "sliding_attention", "full_attention", "sliding_attention", "full_attention"]


def varlen_reference(q, k, v, cu_q, cu_k, max_q, max_k, scale=None, window_size=(-1, -1), enable_gqa=False):
    """varlen flash attention's contract: per sequence, query i sees key j when i + (Lk - Lq) - left <= j <= i + (Lk -
    Lq) + right (right 0: causal, aligned at the end); empty sequences are skipped."""
    left, right = window_size
    outs = []
    for qa, qb, ka, kb in zip(cu_q[:-1].tolist(), cu_q[1:].tolist(), cu_k[:-1].tolist(), cu_k[1:].tolist(),
                              strict=True):
        if qb == qa:
            continue
        i = torch.arange(qb - qa, device=q.device)[:, None] + (kb - ka) - (qb - qa)
        j = torch.arange(kb - ka, device=q.device)[None, :]
        mask = (j <= i + right) & (j >= i - left)
        outs.append(F.scaled_dot_product_attention(q[qa:qb].transpose(0, 1)[None], k[ka:kb].transpose(0, 1)[None],
                                                   v[ka:kb].transpose(0, 1)[None], attn_mask=mask, scale=scale,
                                                   enable_gqa=enable_gqa)[0].transpose(0, 1))
    return torch.cat(outs)


@pytest.fixture(scope="module")
def model():
    torch.manual_seed(0)
    config = Gemma4TextConfig(vocab_size=97, hidden_size=32, intermediate_size=48, num_hidden_layers=len(TYPES),
                              num_attention_heads=4, num_key_value_heads=2, head_dim=8, global_head_dim=16,
                              num_global_key_value_heads=1, attention_k_eq_v=True, sliding_window=WINDOW,
                              layer_types=TYPES, hidden_size_per_layer_input=0, final_logit_softcapping=30.0)
    config._attn_implementation = "sdpa"
    lm = Gemma4TextModel(config).double()  # float64: the two paths agree to rounding, so the tolerances can be tight
    with torch.no_grad():
        for p in lm.parameters():
            p.add_(0.05 * torch.randn_like(p))  # norms and scalars away from 1 so a wrong rule shows
        for layer in lm.layers:
            layer.layer_scalar.fill_(0.9)
    return lm


def sequence(shared, branches, vocab=97):
    """A block layout: one block of ``shared`` tokens (no branches), or a shared block and branches."""
    ids = torch.randint(3, vocab, (shared + sum(branches),))
    if not branches:
        return Encoded(keys=("0",), counts=(2,), input_ids=ids, markers=torch.tensor([shared - 1]),
                       positions=torch.arange(shared), segment_ids=torch.zeros(shared, dtype=torch.int16))
    pos, seg, markers, at = list(range(shared)), [0] * shared, [], shared
    for k, n in enumerate(branches, start=1):
        pos += range(shared, shared + n)
        seg += [k] * n
        at += n
        markers.append(at - 1)
    return Encoded(keys=tuple(str(i) for i in range(len(branches))), counts=(2,) * len(branches), input_ids=ids,
                   markers=torch.tensor(markers), positions=torch.tensor(pos),
                   segment_ids=torch.tensor(seg, dtype=torch.int16))


def rule_a(seg, pos, window=None, bidir=False):
    """Sieve's SegMask.dense for one sequence: [1, 1, L, L], True where a query may see a key."""
    qs, qp, ks, kp = seg[:, None], pos[:, None], seg[None, :], pos[None, :]
    ok = (ks == 0) | (ks == qs)
    if not bidir:
        ok &= kp <= qp
        if window:
            ok &= (qp - kp) < window
    return ok[None, None]


def reference(lm, seqs, bidir):
    """Transformers' own forward, one sequence at a time, with rule A's masks; final hidden states at the markers."""
    outs = []
    for s in seqs:
        seg, pos = s.segment_ids.long(), s.positions
        masks = {"full_attention": rule_a(seg, pos, bidir=bidir), "sliding_attention": rule_a(seg, pos, WINDOW)}
        h = lm(input_ids=s.input_ids[None], position_ids=pos[None], attention_mask=masks, use_cache=False)
        outs.append(h.last_hidden_state[0, s.markers])
    return torch.cat(outs)


PACKS = [
    [(13, []), (11, [5, 7, 3])],
    [(WINDOW - 2, [4, 9]), (WINDOW - 1, [3]), (WINDOW, [6, 2]), (WINDOW + 1, [10, 1, 4])],  # shared block vs window
    [(3, [12, 15])],  # branches longer than the window
]


@pytest.mark.parametrize("attention", ["bidirectional", "causal"])
@pytest.mark.parametrize("layout", PACKS)
def test_packed_blocks_match_transformers_with_rule_a(model, attention, layout):
    torch.manual_seed(1)
    seqs = [sequence(shared, branches) for shared, branches in layout]
    packed = gp.Packed(types.SimpleNamespace(language_model=model), attention)
    p = pack(seqs, None, torch.device("cpu"))
    model.zero_grad()
    ours = packed(p)
    (ours * torch.linspace(-1, 1, ours.numel(), dtype=ours.dtype).view_as(ours)).sum().backward()
    ours_grads = {n: q.grad.clone() for n, q in model.named_parameters() if q.grad is not None}
    model.zero_grad()
    theirs = reference(model, seqs, attention == "bidirectional")
    (theirs * torch.linspace(-1, 1, theirs.numel(), dtype=theirs.dtype).view_as(theirs)).sum().backward()
    torch.testing.assert_close(ours, theirs, atol=1e-10, rtol=1e-9)
    params = dict(model.named_parameters())
    for name in ("layers.0.self_attn.q_proj.weight", "layers.2.self_attn.k_proj.weight",
                 "layers.3.mlp.down_proj.weight", "embed_tokens.weight"):
        param = params[name]
        # Gemma's norms compute in float32 inside a float64 model; a shared row's gradient sums its branches in another
        # order than the masked forward does, so the paths agree to float32 rounding of the largest gradient.
        torch.testing.assert_close(ours_grads[name], param.grad, atol=1e-6 * float(param.grad.abs().max()), rtol=1e-5)


def test_a_branch_never_sees_another(model):
    """Changing one branch's tokens leaves the shared block's and the other branches' readouts as they were."""
    torch.manual_seed(2)
    packed = gp.Packed(types.SimpleNamespace(language_model=model), "bidirectional")
    a = sequence(10, [4, 6, 5])
    b = Encoded(**{**a.__dict__, "input_ids": a.input_ids.clone()})
    b.input_ids[10 + 4: 10 + 4 + 6] = torch.randint(3, 97, (6,))
    with torch.no_grad():
        ra, rb = packed(pack([a], None, torch.device("cpu"))), packed(pack([b], None, torch.device("cpu")))
    torch.testing.assert_close(ra[[0, 2]], rb[[0, 2]])
    assert not torch.allclose(ra[1], rb[1])


def test_the_plan_refuses_scrambled_segments(model):
    s = sequence(6, [3, 3])
    bad = Encoded(**{**s.__dict__, "segment_ids": torch.tensor([0] * 6 + [2] * 3 + [1] * 3, dtype=torch.int16)})
    with pytest.raises(ValueError):
        gp.block_plan(pack([bad], None, torch.device("cpu")), WINDOW)


def test_the_plan_holds_the_global_bounds_on_the_device():
    """``g_cu_t`` and ``m_cu_t`` (the bounds ``Packed.global_attend`` reads) exist when ``block_plan`` returns: built
    later, mid-forward, their host-to-device copy would wait for the GPU work queued before it. Without branches the
    keys' bounds are the queries' own tensor."""
    device = torch.device("cpu")
    plain = gp.block_plan(pack([sequence(9, []), sequence(5, [])], None, device), WINDOW)
    branched = gp.block_plan(pack([sequence(9, []), sequence(11, [5, 7])], None, device), WINDOW)
    for plan in (plain, branched):
        assert {"g_cu_t", "m_cu_t"} <= vars(plan).keys()
        assert plan.g_cu_t.dtype == plan.m_cu_t.dtype == torch.int32
        assert plan.g_cu_t.tolist() == plan.g_cu and plan.m_cu_t.tolist() == plan.m_cu
    assert plain.g_cu_t is plain.q_cu_t
    assert branched.g_cu_t is not branched.q_cu_t


@pytest.mark.parametrize("attention", ["bidirectional", "causal"])
@pytest.mark.parametrize("layout", PACKS)
def test_packed_blocks_match_transformers_at_small_chunk_size(model, monkeypatch, attention, layout):
    """Both non-CUDA fallbacks agree with Transformers across multi-chunk spans and chunk boundaries."""
    monkeypatch.setattr(sliding_attention, "CHUNK", 3)
    monkeypatch.setattr(gp, "GLOBAL_CHUNK", 3)
    test_packed_blocks_match_transformers_with_rule_a(model, attention, layout)


@pytest.mark.parametrize("chunk", [1, 3, 4, sliding_attention.CHUNK])
@pytest.mark.parametrize("layout", PACKS)
def test_sliding_fallback_matches_varlen_reference_on_block_plans(monkeypatch, layout, chunk):
    """Direct forward and backward parity between ``sliding_attention.attend`` off CUDA and ``varlen_reference`` over
    the boundaries ``block_plan`` builds for ``PACKS``."""
    monkeypatch.setattr(sliding_attention, "CHUNK", chunk)
    torch.manual_seed(10 + chunk)
    seqs = [sequence(shared, branches) for shared, branches in layout]
    plan = gp.block_plan(pack(seqs, None, torch.device("cpu")), WINDOW)
    heads, kv_heads, dim, scale = 4, 2, 8, 8 ** -0.5
    tq, tk = plan.q_cu[-1], int(plan.s_cu_t[-1])
    q0 = torch.randn(tq, heads, dim, dtype=torch.float64)
    k0 = torch.randn(tk, kv_heads, dim, dtype=torch.float64)
    v0 = torch.randn(tk, kv_heads, dim, dtype=torch.float64)
    grad_out = torch.randn_like(q0)

    def run(fn):
        q, k, v = (t.clone().requires_grad_(True) for t in (q0, k0, v0))
        out = fn(q, k, v)
        out.backward(grad_out)
        return out, q.grad, k.grad, v.grad

    got = run(lambda q, k, v: sliding_attention.attend(q, k, v, plan.q_cu_t, plan.s_cu_t, plan.max_q, plan.max_s,
                                                       scale, WINDOW - 1))
    want = run(lambda q, k, v: varlen_reference(q, k, v, plan.q_cu_t, plan.s_cu_t, plan.max_q, plan.max_s,
                                                scale=scale, window_size=(WINDOW - 1, 0), enable_gqa=True))
    for g, w in zip(got, want, strict=True):
        torch.testing.assert_close(g, w, atol=1e-12, rtol=1e-12)


@pytest.mark.parametrize("chunk", [1, 3, 5])
def test_sliding_fallback_edge_cases_and_memory_bounds(monkeypatch, chunk):
    """Window edge cases (0, smaller/equal/larger than sequence, single token, mixed empty sequences, GQA/MHA),
    all-empty packs, invalid inputs, and bounded query/key slices per SDPA call."""
    monkeypatch.setattr(sliding_attention, "CHUNK", chunk)
    torch.manual_seed(20 + chunk)
    cases = [
        ([0, 1], [0, 1], 0, 4, 4),
        ([0, 1], [0, 5], 2, 4, 2),
        ([0, 7], [0, 7], 0, 4, 2),
        ([0, 7], [0, 7], 6, 4, 2),
        ([0, 7], [0, 7], 20, 4, 2),
        ([0, 0, 6, 6, 11], [0, 3, 13, 13, 21], 4, 4, 2),
        ([0, 15, 22], [0, 15, 29], 5, 4, 1),
    ]
    for q_bounds, k_bounds, window, heads, kv_heads in cases:
        q_cu = torch.tensor(q_bounds, dtype=torch.int32)
        k_cu = torch.tensor(k_bounds, dtype=torch.int32)
        q = torch.randn(q_bounds[-1], heads, 8, dtype=torch.float64)
        k = torch.randn(k_bounds[-1], kv_heads, 8, dtype=torch.float64)
        v = torch.randn(k_bounds[-1], kv_heads, 8, dtype=torch.float64)
        calls: list[tuple[int, int]] = []
        real_sdpa = F.scaled_dot_product_attention

        def spy(qq, kk, vv, *args, _real=real_sdpa, _calls=calls, **kwargs):
            _calls.append((qq.shape[2], kk.shape[2]))
            return _real(qq, kk, vv, *args, **kwargs)

        with monkeypatch.context() as m:
            m.setattr(sliding_attention, "F", types.SimpleNamespace(scaled_dot_product_attention=spy))
            got = sliding_attention.attend(q, k, v, q_cu, k_cu, max(q_cu.diff().tolist()), max(k_cu.diff().tolist()),
                                           0.35, window)
        want = varlen_reference(q, k, v, q_cu, k_cu, max(q_cu.diff().tolist()), max(k_cu.diff().tolist()), scale=0.35,
                                window_size=(window, 0), enable_gqa=kv_heads != heads)
        torch.testing.assert_close(got, want, atol=1e-12, rtol=1e-12)
        assert calls and all(ql <= chunk and kl <= chunk + window for ql, kl in calls)

    empty_q = torch.empty(0, 4, 8, dtype=torch.float64)
    empty_k = torch.empty(0, 2, 8, dtype=torch.float64)
    zeros = torch.tensor([0, 0], dtype=torch.int32)
    out = sliding_attention.attend(empty_q, empty_k, empty_k, zeros, zeros, 0, 0, 1.0, 4)
    assert out.shape == (0, 4, 8) and out.dtype == torch.float64

    q1 = torch.randn(4, 4, 8)
    k1 = torch.randn(2, 2, 8)
    with pytest.raises(ValueError, match="without a key"):
        sliding_attention.attend(q1, k1, k1, torch.tensor([0, 4], dtype=torch.int32),
                                 torch.tensor([0, 2], dtype=torch.int32), 4, 2, 1.0, 2)
    with pytest.raises(ValueError, match="non-negative"):
        sliding_attention.attend(q1, q1, q1, torch.tensor([0, 4], dtype=torch.int32),
                                 torch.tensor([0, 4], dtype=torch.int32), 4, 4, 1.0, -1)
    with pytest.raises(ValueError, match="query sequences"):
        sliding_attention.attend(q1, q1, q1, torch.tensor([0, 4], dtype=torch.int32),
                                 torch.tensor([0, 2, 4], dtype=torch.int32), 4, 2, 1.0, 2)


@pytest.mark.parametrize("causal", [False, True])
@pytest.mark.parametrize("chunk", [1, 3, 5])
def test_global_fallback_chunking_and_memory_bounds(monkeypatch, causal, chunk):
    """Chunked ``Packed._global`` matches unchunked SDPA (forward and backward) and caps query rows per SDPA call."""
    torch.manual_seed(30 + chunk + int(causal))
    q_bounds = [0, 7, 7, 13, 14]
    k_bounds = [0, 7, 10, 21, 28]
    q0 = torch.randn(1, q_bounds[-1], 4, 16, dtype=torch.float64)
    k0 = torch.randn(1, k_bounds[-1], 2, 16, dtype=torch.float64)
    v0 = torch.randn(1, k_bounds[-1], 2, 16, dtype=torch.float64)
    lens = torch.zeros(len(q_bounds) - 1, 2, 4, dtype=torch.int32)
    grad_out = torch.randn(q_bounds[-1], 4 * 16, dtype=torch.float64)

    def run(step):
        q, k, v = (t.clone().requires_grad_(True) for t in (q0, k0, v0))
        calls: list[int] = []
        real_sdpa = F.scaled_dot_product_attention

        def spy(qq, kk, vv, *args, _real=real_sdpa, _calls=calls, **kwargs):
            _calls.append(qq.shape[2])
            return _real(qq, kk, vv, *args, **kwargs)

        with monkeypatch.context() as m:
            m.setattr(gp, "GLOBAL_CHUNK", step)
            m.setattr(gp, "F", types.SimpleNamespace(scaled_dot_product_attention=spy))
            out = gp.Packed._global(q, k, v, q_bounds, k_bounds, lens, causal, 0.25)
        out.backward(grad_out)
        return (out, q.grad, k.grad, v.grad), calls

    want, _ = run(10_000)
    got, calls = run(chunk)
    for g, w in zip(got, want, strict=True):
        torch.testing.assert_close(g, w, atol=1e-12, rtol=1e-12)
    assert calls and all(ql <= chunk for ql in calls)

    empty = gp.Packed._global(q0[:, :0], k0, v0, [0, 0], [0, 4], lens[:1], causal, 0.25)
    assert empty.shape == (0, 4 * 16)
    if causal:
        with pytest.raises(ValueError, match="without a key"):
            gp.Packed._global(q0[:, :6], k0[:, :4], v0[:, :4], [0, 6], [0, 4], lens[:1], True, 0.25)


@pytest.mark.skipif(not torch.backends.mps.is_available(), reason="needs MPS")
def test_non_cuda_fallbacks_match_cpu_on_mps(monkeypatch):
    """Both fallbacks and the packed Gemma forward match CPU on Apple Silicon MPS, including causal head_dim=512
    global attention where MPS's native is_causal=True kernel corrupts half/bf16 outputs."""
    mps = torch.device("mps")
    torch.manual_seed(42)

    # Sliding fallback (head_dim=256, GQA, multi-chunk with shared-block + branch)
    q_cu = torch.tensor([0, 80, 120], dtype=torch.int32)
    k_cu = torch.tensor([0, 80, 160], dtype=torch.int32)
    qs = torch.randn(120, 4, 256, dtype=torch.float32)
    ks = torch.randn(160, 2, 256, dtype=torch.float32)
    vs = torch.randn(160, 2, 256, dtype=torch.float32)
    with monkeypatch.context() as m:
        m.setattr(sliding_attention, "CHUNK", 32)
        want_s = sliding_attention.attend(qs, ks, vs, q_cu, k_cu, 80, 80, 256 ** -0.5, 31)
        for dtype, atol in ((torch.float32, 1e-4), (torch.bfloat16, 2e-2), (torch.float16, 1e-2)):
            got_s = sliding_attention.attend(qs.to(mps, dtype), ks.to(mps, dtype), vs.to(mps, dtype),
                                             q_cu.to(mps), k_cu.to(mps), 80, 80, 256 ** -0.5, 31)
            torch.testing.assert_close(got_s.cpu().float(), want_s, atol=atol, rtol=1e-2)

    # Global fallback (head_dim=512, length >= 64, causal + bidirectional, bf16 + fp16)
    qg = torch.randn(1, 96, 4, 512, dtype=torch.float32)
    kg = torch.randn(1, 128, 2, 512, dtype=torch.float32)
    vg = torch.randn(1, 128, 2, 512, dtype=torch.float32)
    q_bounds, k_bounds = [0, 64, 96], [0, 64, 128]
    lens = torch.zeros(2, 2, 4, dtype=torch.int32)
    with monkeypatch.context() as m:
        m.setattr(gp, "GLOBAL_CHUNK", 64)
        for causal in (False, True):
            want_g = gp.Packed._global(qg, kg, vg, q_bounds, k_bounds, lens, causal, 512 ** -0.5)
            for dtype, atol in ((torch.float32, 1e-4), (torch.bfloat16, 2e-2), (torch.float16, 1e-2)):
                got_g = gp.Packed._global(qg.to(mps, dtype), kg.to(mps, dtype), vg.to(mps, dtype),
                                          q_bounds, k_bounds, lens.to(mps), causal, 512 ** -0.5)
                torch.testing.assert_close(got_g.cpu().float(), want_g, atol=atol, rtol=1e-2)

    # End-to-end tiny Gemma 4 packed forward on MPS vs CPU
    config = Gemma4TextConfig(vocab_size=97, hidden_size=32, intermediate_size=48, num_hidden_layers=len(TYPES),
                              num_attention_heads=4, num_key_value_heads=2, head_dim=8, global_head_dim=16,
                              num_global_key_value_heads=1, attention_k_eq_v=True, sliding_window=WINDOW,
                              layer_types=TYPES, hidden_size_per_layer_input=0, final_logit_softcapping=30.0)
    config._attn_implementation = "sdpa"
    lm_cpu = Gemma4TextModel(config).float().eval()
    with torch.no_grad():
        for p in lm_cpu.parameters():
            p.add_(0.05 * torch.randn_like(p))
        for layer in lm_cpu.layers:
            layer.layer_scalar.fill_(0.9)
    lm_mps = Gemma4TextModel(config).float().eval()
    lm_mps.load_state_dict(lm_cpu.state_dict())
    lm_mps.to(mps)
    seqs = [sequence(shared, branches) for shared, branches in PACKS[0]]
    with torch.inference_mode(), monkeypatch.context() as m:
        m.setattr(sliding_attention, "CHUNK", 4)
        m.setattr(gp, "GLOBAL_CHUNK", 4)
        for attention in ("bidirectional", "causal"):
            want_m = gp.Packed(types.SimpleNamespace(language_model=lm_cpu), attention)(pack(seqs, None,
                                                                                             torch.device("cpu")))
            got_m = gp.Packed(types.SimpleNamespace(language_model=lm_mps), attention)(pack(seqs, None, mps))
            torch.testing.assert_close(got_m.cpu(), want_m, atol=1e-4, rtol=1e-4)


def test_gemma_norm_eps_supports_variance_epsilon_and_legacy_eps():
    """Gemma fused and FP8 norm helpers accept both ``variance_epsilon`` (Transformers >=5.25) and ``eps``."""
    from karpo_decision.families.gemma import fused
    from karpo_decision.serve import fp8

    x = torch.randn(1, 4, 8)
    weight = torch.ones(8)
    legacy = types.SimpleNamespace(weight=weight, with_scale=True, eps=1e-5)
    modern = types.SimpleNamespace(weight=weight, with_scale=True, variance_epsilon=1e-5)
    assert fused.norm_eps(legacy) == 1e-5
    assert fused.norm_eps(modern) == 1e-5
    torch.testing.assert_close(fused.norm(legacy, x), fused.norm(modern, x))
    q_legacy, q_modern = fp8.norm(legacy, x), fp8.norm(modern, x)
    assert torch.equal(q_legacy.values.view(torch.uint8), q_modern.values.view(torch.uint8))
    assert torch.equal(q_legacy.scale, q_modern.scale)
    with pytest.raises(AttributeError, match="RMSNorm epsilon"):
        fused.norm_eps(types.SimpleNamespace(weight=weight, with_scale=True))

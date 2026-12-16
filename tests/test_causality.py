"""Check both isolated mechanisms and the full LM on fixed synthetic inputs."""
from copy import deepcopy
from pathlib import Path
import sys
import unittest

import torch
from torch.nn import functional as F

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "python"))
import tensegrity_lm as lm


def small_model(skip=0.4):
    return lm.DASTensegrityLM(lm.TensegrityConfig(
        vocab_size=37, dim=32, depth=4, num_heads=2, num_struts=3,
        top_k=2, strut_hidden=8, metabolic_skip_ratio=skip, engram_buckets=32,
    ))

CUTS = (1, 2, 3, 4, 31, 32, 33, 63, 64, 65)


@torch.no_grad()
def check_prefix(forward, vocabulary, device="cpu", tol=2e-5):
    seq = torch.randint(vocabulary, (2, 67), device=device)
    ref = forward(seq)
    largest = 0.
    for cut in CUTS:
        changed = seq.clone()
        changed[:, cut:] = (changed[:, cut:] + 11) % vocabulary
        changed[1] = (changed[1] + 3) % vocabulary
        expected = ref[:1, :cut]
        for got in (forward(changed)[:1, :cut], forward(seq[:1, :cut])):
            torch.testing.assert_close(got, expected, atol=tol, rtol=0)
            largest = max(largest, (got - expected).abs().max().item())
    print("prefix max absolute error", device, largest)


def serial(net, x):
    b, t, d = x.shape
    heads, width = net.num_heads, net.head_dim

    def split(proj):
        return proj(x).view(b, t, heads, width).transpose(1, 2)

    q = F.normalize(net.qrope(split(net.q_proj)), dim=-1) / width**0.5
    k = F.normalize(net.qrope(split(net.k_proj)), dim=-1)
    v = split(net.v_proj)
    gates = net.gate_proj(x).reshape(b, t, heads, 2)
    s = x.new_zeros((b, heads, width, width))
    out = []
    for i in range(t):
        s = s * torch.sigmoid(gates[:, i, :, 0] + 2.5)[..., None, None]
        step = 2 * torch.sigmoid(gates[:, i, :, 1] - 0.5)[..., None]
        key = k[:, :, i]
        e = step * (v[:, :, i] - (s @ key.unsqueeze(-1)).squeeze(-1))
        s = s + e.unsqueeze(-1) * key.unsqueeze(-2)
        out.append((s @ q[:, :, i, :, None]).squeeze(-1).reshape(b, d))
    return net.o_proj(net.out_norm(torch.stack(out, 1)))


class Causality(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(73)
        torch.set_num_threads(1)

    def test_delta_recurrence_and_gradient(self):
        net = lm.QuatGatedDeltaNet(8, 2)
        x = torch.randn(2, 67, 8, requires_grad=True)
        weights = torch.randn_like(x)
        ref = serial(net, x)
        inputs = (x, net.gate_proj.weight)
        ref_grad = torch.autograd.grad((weights * ref).sum(), inputs)
        for size in (1, 7, 32, 64):
            net.chunk_size = size
            got = net(x)
            torch.testing.assert_close(got, ref, atol=2e-5, rtol=2e-5)
            grads = torch.autograd.grad((weights * got).sum(), inputs)
            for g, r in zip(grads, ref_grad):
                torch.testing.assert_close(g, r, atol=5e-5, rtol=5e-5)
        # Extreme closed/fully open gates must not create 0/0 or overflow.
        with torch.no_grad():
            net.gate_proj.bias[0::2].copy_(torch.tensor([-1000., 1000.]))
        torch.testing.assert_close(net(x), serial(net, x), atol=2e-5, rtol=2e-5)
        suffix_grad = torch.autograd.grad(net(x)[:, :33].sum(), x)[0][:, 33:]
        self.assertEqual(suffix_grad.count_nonzero().item(), 0)

    def test_gate_ties_and_window(self):
        x = torch.zeros(2, 67, 8)
        x[1, :, :] = torch.arange(67)[:, None] ** 2
        mask = lm.causal_surprise_mask(x, 0.8)
        self.assertEqual(mask[0].sum().item(), 1)
        self.assertTrue(mask[1].all())
        self.assertFalse(lm.causal_surprise_mask(x, 1.).any())
        self.assertTrue(lm.causal_surprise_mask(x, 0.).all())
        for cut in CUTS:
            self.assertTrue(torch.equal(lm.causal_surprise_mask(x[:, :cut], .8), mask[:, :cut]))
        self.assertEqual(lm.route_experts(torch.zeros(1, 4), 2)[1].tolist(), [[0, 1]])

    @torch.no_grad()
    def test_original_suffix_witnesses(self):
        block = lm.SymplecticBlock(8, 0, num_heads=2, num_struts=2, strut_hidden=8)
        for module, cut, scale in [(block.f_seq, 33, 1), (block.g_moe, 16, 100)]:
            x = torch.randn(1, 64, 8)
            y = x.clone()
            y[:, cut:] = scale * torch.randn_like(y[:, cut:])
            torch.testing.assert_close(module(x)[:, :cut], module(y)[:, :cut], rtol=0, atol=1e-6)

    def test_full_model(self):
        net = small_model().eval()
        check_prefix(lambda x: net(x)[0], 37)

    def test_inverse_and_training(self):
        for skip in (.4, 1.):
            rev = small_model(skip).train()
            ordinary = deepcopy(rev)
            ordinary.cfg.use_reversible_autograd = False
            seq = torch.randint(37, (2, 65))
            with torch.no_grad():
                h = rev.tok_emb(seq) + rev.engram(seq)
                x, y = h.chunk(2, dim=-1)
                for block in rev.blocks:
                    x, y = block.forward_step(x, y)
                for block in reversed(rev.blocks):
                    y = y - block.res_scale * block.g_moe(x)
                    x = x - block.res_scale * block.f_seq(y)
                torch.testing.assert_close(torch.cat((x, y), dim=-1), h, atol=1e-5, rtol=0)
            for model in (rev, ordinary):
                for _ in range(2):  # exercise accumulation
                    _, loss = model(seq[:, :-1], seq[:, 1:])
                    loss.backward()
            for p, q in zip(rev.parameters(), ordinary.parameters()):
                torch.testing.assert_close(p.grad, q.grad, atol=1e-5, rtol=1e-4)
            if skip == 1:
                self.assertIsNone(rev.blocks[0].g_moe.router.weight.grad)

    @unittest.skipUnless(torch.cuda.is_available(), "requires CUDA")
    def test_cuda_fp32_and_amp(self):
        model = small_model().cuda().eval()
        check_prefix(lambda x: model(x)[0], 37, "cuda", tol=1e-4)
        model.train()
        ids = torch.randint(37, (2, 65), device="cuda")
        ordinary = deepcopy(model)
        ordinary.cfg.use_reversible_autograd = False
        for dtype in (torch.float16, torch.bfloat16):
            if dtype == torch.bfloat16 and not torch.cuda.is_bf16_supported():
                continue
            for net in (model, ordinary):
                net.zero_grad(set_to_none=True)
                with torch.amp.autocast("cuda", dtype=dtype):
                    _, loss = net(ids[:, :-1], ids[:, 1:])
                loss.backward()
            for p, q in zip(model.parameters(), ordinary.parameters()):
                if p.grad is not None:
                    self.assertTrue(torch.isfinite(p.grad).all())
                torch.testing.assert_close(p.grad, q.grad, atol=1e-5, rtol=1e-4)


if __name__ == "__main__":
    unittest.main()

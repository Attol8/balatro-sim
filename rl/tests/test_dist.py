"""dist.selection_score (vectorized) equals dist.selection (sequential) on sampled sets."""

import torch

from balatro_rl import dist


def test_selection_score_matches_loop():
    g = torch.Generator().manual_seed(0)
    B, T = 4096, 32
    for _ in range(5):
        logits = torch.randn(B, T, generator=g) * 2
        mask = torch.rand(B, T, generator=g) < 0.4
        force = (torch.rand(B, T, generator=g) < 0.05) & mask
        n_mask = mask.sum(1)
        lo = torch.randint(0, 3, (B,), generator=g).minimum(n_mask)
        hi = (lo + torch.randint(0, 4, (B,), generator=g)).minimum(n_mask)
        hi = hi.maximum(force.sum(1))  # feasible, as the env guarantees
        lo = lo.maximum(force.sum(1)).minimum(hi)
        sel, lp, h = dist.selection(logits, mask, force, lo, hi)
        sel2, lp2, h2 = dist.selection(logits, mask, force, lo, hi, sel)
        sel3, lp3, h3 = dist.selection_score(logits, mask, force, lo, hi, sel)
        assert torch.equal(sel, sel2) and torch.equal(sel, sel3)
        assert torch.allclose(lp, lp3, atol=1e-5) and torch.allclose(lp2, lp3, atol=1e-5)
        assert torch.allclose(h, h3, atol=1e-5)
        n = sel.sum(1)
        ok = hi > 0
        assert bool(((n[ok] >= lo[ok]) & (n[ok] <= hi[ok])).all())


def test_selection_greedy_picks_highest_logits():
    logits = torch.tensor([
        [-5.0, -1.0, -3.0, -2.0],  # all negative, lo=1 -> must pick slot 1 (not rightmost 3)
        [1.0, 5.0, 2.0, 4.0],      # all positive, hi=2 -> must pick slots 1 and 3 (not leftmost 0,1)
        [-2.0, 3.0, 0.5, -1.0],    # 2 positive, [1,3] -> picks 1 and 2
    ])
    mask = torch.ones((3, 4), dtype=torch.bool)
    force = torch.zeros((3, 4), dtype=torch.bool)
    lo = torch.tensor([1, 1, 1])
    hi = torch.tensor([3, 2, 3])
    sel, lp, h = dist.selection_greedy(logits, mask, force, lo, hi)
    expected = torch.tensor([
        [False, True, False, False],
        [False, True, False, True],
        [False, True, True, False],
    ])
    assert torch.equal(sel, expected), f"got {sel}, want {expected}"
    assert torch.isfinite(lp).all() and torch.isfinite(h).all()


def test_distributional_critic_and_single_pass_greedy():
    from balatro_rl.net import Critic, NetConfig, Policy

    cfg = NetConfig(n_tokens=16, n_types=32, feat_dim=12, d_model=32, n_layers=2, n_heads=2, d_ff=64,
                    n_action_types=6, n_value_bins=51, v_min=-0.1, v_max=2.0)
    critic = Critic(cfg)
    types = torch.randint(1, 32, (8, 16))
    feats = torch.randn(8, 16, 12)
    pad = torch.zeros(8, 16, dtype=torch.bool)
    out = critic(types, feats, pad)
    assert out.shape == (8, 51)
    v = critic.expected(out)
    assert v.shape == (8,) and torch.isfinite(v).all()
    targets = torch.tensor([0.0, 0.06, 0.4, 1.0, 1.48, 1.9, -0.05, 0.8])
    probs = critic.target_probs(targets)
    assert torch.allclose(probs.sum(-1), torch.ones(8), atol=1e-5)
    # Expected value of the HL-Gauss target distribution closely tracks the scalar target.
    recon = (probs * critic.bins).sum(-1)
    assert torch.allclose(recon, targets, atol=0.03), f"recon {recon} vs {targets}"
    loss = critic.value_loss(out, targets)
    loss.backward()
    assert torch.isfinite(loss)

    # Single-pass greedy in Policy.forward matches 3-pass argmax.
    pcfg = NetConfig(n_tokens=16, n_types=32, feat_dim=12, d_model=32, n_layers=2, n_heads=2, d_ff=64,
                     n_action_types=6, n_value_bins=51, v_min=-0.1, v_max=2.0, pub_value=True)
    pol = Policy(pcfg).eval()
    tmask = torch.ones(8, 6, dtype=torch.bool)
    pmask = torch.ones(8, 6, 16, dtype=torch.bool)
    with torch.no_grad():
        at1, pt1, tl1, pl1, sl1 = pol(types, feats, pad, tmask, pmask, greedy=True)
        _, _, tl2, _, _ = pol(types, feats, pad, tmask, pmask)
        at2 = tl2.argmax(-1)
        _, _, _, pl2, _ = pol(types, feats, pad, tmask, pmask, action_type=at2)
        pt2 = pl2.argmax(-1)
        _, _, _, _, sl2 = pol(types, feats, pad, tmask, pmask, action_type=at2, ptr=pt2)
        at3, pt3, _, _, sl3, pv = pol.forward_with_val(types, feats, pad, tmask, pmask, greedy=True)
    assert torch.equal(at1, at2) and torch.equal(pt1, pt2) and torch.allclose(sl1, sl2, atol=1e-5)
    assert torch.equal(at1, at3) and torch.equal(pt1, pt3) and torch.allclose(sl1, sl3, atol=1e-5)
    assert pv.shape == (8, 51) and torch.isfinite(pol.pub_v.expected(pv)).all()
    pv_loss = pol.pub_v.loss(pv, targets)
    assert torch.isfinite(pv_loss)


if __name__ == "__main__":
    test_selection_score_matches_loop()
    test_selection_greedy_picks_highest_logits()
    test_distributional_critic_and_single_pass_greedy()
    print("ok")

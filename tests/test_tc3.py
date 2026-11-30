"""TC3 (schema tc3-v1) checks: legal tokens, whole-history noninterference for actor and critic, ordering, reset and
parallel isolation, padding, causality, targets, gradients, picks, reward accounting, seeding, checkpoint schema,
and a synthetic memory check. The synthetic check tests the implementation only, not screening value."""
import numpy as np
import pandas as pd
import pytest
import torch

from l2s.torchsim import core, hist, pg, vec

ACTIONS = [0, 1, 2, 3, 4, 5, 6, 8]
T, B = 4, 8


@pytest.fixture(scope="module")
def small():
    r = np.random.default_rng(0)
    X = r.normal(size=(500, 24)).astype(np.float32)
    y = (X[:, :3].sum(1) + r.normal(size=500)).astype(np.float32)
    return X, y


def _henv(small, y=None, rich=True):
    X, y0 = small
    Xg, G, gn, yt = core.build_shared(X, y0 if y is None else y, "cpu")
    bc = core.BatchCore(Xg, G, gn, yt, tau=1.5, pool=300, T=T, B=B, members=3, predictor="hybrid", k=16, shrink=2.0)
    env = vec.BatchScreenEnv(bc, "full", None, None, actions=ACTIONS)
    Zg = hist.fit_projection(Xg, np.arange(300))
    s_y = float(np.std(y0[:300]))                    # fixed constant from the original training labels (like tau)
    return hist.HistEnv(env, Zg, s_y, rich=rich), np.arange(500)


def _agent(henv, genes, kind, seed=0, n_envs=4):
    tok = henv.reset([0], genes)
    return hist.SeqAgent(kind, 8, tok["sum"].shape[-1], seed=seed, n_envs=n_envs)


def test_projection_uses_training_genes_only(small):
    X, _ = small
    Xg = torch.as_tensor(X)
    Z1 = hist.fit_projection(Xg, np.arange(300))
    X2 = Xg.clone()
    X2[300:] = X2[300:] * 5 + 1                                 # change non-training genes only
    Z2 = hist.fit_projection(X2, np.arange(300))
    assert torch.allclose(Z1[:300], Z2[:300], atol=1e-5)


def test_tokens_masking_and_order(small):
    henv, genes = _henv(small)
    tok = henv.reset([1, 2], genes)
    c = henv.core
    assert torch.equal(tok["prev"].argmax(-1), torch.full((2,), 8))   # sentinel = initial random batch
    assert int(tok["mask"].sum(1).max()) == B and tok["mask"].shape[1] == B * (T + 1)
    meas = c.order[:, :B]
    assert torch.allclose(tok["meas"][:, :B, hist.C_Y], c.Yp.gather(1, meas) / henv.s_y)
    assert float(tok["meas"][:, B:].abs().sum()) == 0.0                # padding is empty
    cand = tok["cand"]
    assert float(cand[..., [hist.C_Y, hist.C_HIT, hist.C_ROUND, hist.C_MEAS]].abs().sum()) == 0.0   # no labels
    pos = henv.props.reshape(2, -1)
    assert not c.lab.gather(1, pos).any()                              # candidates are unmeasured
    a = torch.tensor([3, 5])
    tok2, _, _, _ = henv.step(a)
    assert torch.equal(tok2["prev"].argmax(-1), a)                     # previous action of this round
    assert int(tok2["mask"].sum(1).min()) == 2 * B
    assert torch.allclose(tok2["meas"][:, B:2 * B, hist.C_ROUND], torch.full((2, B), 1 / (T + 1)))
    assert torch.equal(tok2["meas"][:, B:2 * B, hist.C_Y] * henv.s_y, c.Yp.gather(1, c.order[:, B:2 * B]))


def _trace(agent, henv, genes, seeds, gen_seed=11):
    agent.gen.manual_seed(gen_seed)
    toks, A, R, D = agent.rollout(henv, genes, seeds)
    with torch.no_grad():
        lg, v = agent.actor.forward_seq(toks), agent.critic.forward_seq(toks)
    return toks, A, lg, v, henv.core.order.clone(), henv.core.hits.clone()


@pytest.mark.parametrize("kind", hist.CONDITIONS)
def test_noninterference_whole_history(small, kind):
    henv, genes = _henv(small)
    agent = _agent(henv, genes, kind, seed=3)
    seeds = [1, 2, 3]
    toks1, A1, lg1, v1, order1, hits1 = _trace(agent, henv, genes, seeds)
    c = henv.core
    measured = set(c.idx.gather(1, order1).flatten().tolist())
    in_pool = set(c.idx.flatten().tolist())
    unmeasured = sorted(in_pool - measured)
    _, y = small
    y2 = y.copy()
    g = np.random.default_rng(5)
    y2[unmeasured] = g.permutation(y2[unmeasured]) * 3                  # unmeasured labels changed
    henv2, _ = _henv(small, y2)
    toks2, A2, lg2, v2, order2, hits2 = _trace(agent, henv2, genes, seeds)
    assert not torch.equal(hits1, hits2)                               # evaluator truth changed
    assert torch.equal(A1, A2) and torch.equal(order1, order2)         # fixed-RNG sampled actions, same picks
    for k in toks1:
        assert torch.equal(toks1[k], toks2[k]), k                      # every step token of the history
    assert torch.equal(lg1, lg2) and torch.equal(v1, v2)               # actor and critic


def test_reset_and_parallel_isolation(small):
    henv, genes = _henv(small)
    agent = _agent(henv, genes, "gru_rich", seed=1)
    toks_a, A_a, _, _ = agent.rollout(henv, genes, [7, 9], greedy=True)
    toks_b, A_b, _, _ = agent.rollout(henv, genes, [9], greedy=True)
    toks_c, A_c, _, _ = agent.rollout(henv, genes, [7, 9], greedy=True)   # second reset: fresh hidden state
    assert torch.equal(A_a, A_c)
    assert torch.equal(A_a[:, 1], A_b[:, 0])
    with torch.no_grad():
        la = agent.actor.forward_seq(toks_a)[:, 1]
        lb = agent.actor.forward_seq(toks_b)[:, 0]
    assert torch.allclose(la, lb, atol=1e-5)


def test_padding_invariance(small):
    henv, genes = _henv(small)
    tok = henv.reset([4], genes)
    enc = hist.SetEncoder(8)
    m2 = tok["meas"].clone()
    m2[~tok["mask"]] = torch.randn(int((~tok["mask"]).sum()), hist.D_TOK) * 100
    with torch.no_grad():
        assert torch.equal(enc(tok["meas"], tok["mask"], tok["cand"]), enc(m2, tok["mask"], tok["cand"]))


@pytest.mark.parametrize("kind", ["gru_summary", "gru_rich"])
def test_no_future_access_and_step_equivalence(small, kind):
    henv, genes = _henv(small)
    agent = _agent(henv, genes, kind, seed=2)
    toks, A, _, _ = agent.rollout(henv, genes, [5, 6])
    k = 2
    toks2 = {key: v.clone() for key, v in toks.items()}
    for key in ("sum", "prev", "meas", "cand"):
        toks2[key][k:] = torch.randn_like(toks2[key][k:])
    with torch.no_grad():
        o1, o2 = agent.actor.forward_seq(toks), agent.actor.forward_seq(toks2)
        assert torch.equal(o1[:k], o2[:k]) and not torch.equal(o1[k:], o2[k:])
        h, steps = None, []
        for t in range(toks["sum"].shape[0]):
            out, h = agent.actor.step(hist.slice_tokens(toks, t), h)
            steps.append(out)
    assert torch.allclose(torch.stack(steps), o1, atol=1e-5)          # rollout path == training path


@pytest.mark.parametrize("kind", hist.CONDITIONS)
def test_update_targets_gradients_picks_rewards(small, kind):
    henv, genes = _henv(small)
    agent = _agent(henv, genes, kind, seed=1)
    seeds = [10, 11, 12, 13]
    henv.reset(seeds, genes)
    found0 = henv.core.found.clone()
    toks, A, R, D = agent.rollout(henv, genes, seeds)
    c = henv.core
    assert all(len(set(row.tolist())) == B * (T + 1) for row in c.order)            # unique picks over campaign
    assert torch.allclose(R.sum(0) * c.n_hits, c.found - found0, atol=1e-4)        # exact reward accounting
    assert toks["sum"].shape[0] == T + 1 and A.shape[0] == T                      # no time padding
    assert float(D[-1].min()) == 1.0 and float(D[:-1].max()) == 0.0
    info = agent.update(toks, A, R, D)
    assert agent.last_adv_requires_grad is False
    assert np.isfinite(info["grad_norm_actor"]) and np.isfinite(info["grad_norm_critic"])
    for p in list(agent.actor.parameters()) + list(agent.critic.parameters()):
        assert torch.isfinite(p).all()


def test_terminal_bootstrap_removed():
    R = torch.tensor([[1.0], [2.0]])
    D = torch.tensor([[0.0], [1.0]])
    V2 = torch.tensor([[5.0], [1e6]])
    assert torch.allclose(pg.compute_targets(R, V2, D, "a2c", 1.0), torch.tensor([[6.0], [2.0]]))


def test_deterministic_seeding(small):
    henv, genes = _henv(small)
    a1, a2 = _agent(henv, genes, "gru_rich", seed=4), _agent(henv, genes, "gru_rich", seed=4)
    for p, q in zip(a1.actor.parameters(), a2.actor.parameters()):
        assert torch.equal(p, q)
    r1 = a1.rollout(henv, genes, [20, 21])
    r2 = a2.rollout(henv, genes, [20, 21])
    assert torch.equal(r1[1], r2[1])
    a1.update(*r1)
    a2.update(*r2)
    for p, q in zip(a1.critic.parameters(), a2.critic.parameters()):
        assert torch.equal(p, q)


def test_checkpoint_schema(small, tmp_path):
    henv, genes = _henv(small)
    ag = _agent(henv, genes, "gru_summary")
    ag.save(tmp_path / "p.pt")
    ag2 = _agent(henv, genes, "gru_summary", seed=9)
    ag2.load(tmp_path / "p.pt")
    for p, q in zip(ag.actor.parameters(), ag2.actor.parameters()):
        assert torch.equal(p, q)
    with pytest.raises(ValueError):
        _agent(henv, genes, "gru_rich").load(tmp_path / "p.pt")
    old = pg.PGAgent(32, 8, "a2c", 1e-3, 1.0)                           # TC2 checkpoint has no tc3 schema
    old.save(tmp_path / "old.pt")
    with pytest.raises(ValueError):
        _agent(henv, genes, "ff_summary").load(tmp_path / "old.pt")


def _cue_tokens(n, visible, gen):
    """3 rounds; cue in {0,1}. Targets: action 2 at rounds 1-2 (so `prev` never reveals the cue), cue at round 3."""
    cue = torch.randint(0, 2, (n,), generator=gen)
    s = torch.zeros(3, n, 4)
    s[:, :, 0] = torch.arange(3).float()[:, None] / 3
    s[:, :, 3] = 1.0
    for t in range(3):
        if visible or t == 0:
            s[t, :, 1] = cue.float() * 2 - 1
    A = torch.stack([torch.full((n,), 2), torch.full((n,), 2), cue])
    prev = torch.nn.functional.one_hot(torch.stack([torch.full((n,), 3), A[0], A[1]]), 4).float()
    return {"sum": s, "prev": prev}, A


@pytest.mark.parametrize("visible", [False, True])
def test_memory_sanity_synthetic(visible):
    gen = torch.Generator().manual_seed(0)
    tr_tok, tr_A = _cue_tokens(32, visible, gen)                        # 32 synthetic training campaigns per fit
    te_tok, te_A = _cue_tokens(256, visible, gen)
    acc = {}
    for kind in ("ff_summary", "gru_summary"):
        ag = hist.SeqAgent(kind, 3, 4, seed=0)
        hist.fit_clone(ag, tr_tok, tr_A, torch.zeros(3, 32), eps=0.0, epochs=300, lr=1e-2, clock_only=False)
        with torch.no_grad():
            acc[kind] = float((ag.actor.forward_seq(te_tok)[2].argmax(-1) == te_A[2]).float().mean())
    assert acc["gru_summary"] > 0.95                                     # memory exploited when needed
    if visible:
        assert acc["ff_summary"] > 0.95                                  # current observation suffices
    else:
        assert acc["ff_summary"] < 0.7                                   # memoryless control cannot recall the cue


@pytest.mark.parametrize("kind", hist.CONDITIONS)
def test_clock_only_clone_ignores_other_inputs(small, kind):
    henv, genes = _henv(small)
    agent = _agent(henv, genes, kind, seed=0)
    toks, A, R, _ = agent.rollout(henv, genes, [30, 31])
    hist.fit_clone(agent, toks, A, R, epochs=5)
    t2 = {k: v.clone() for k, v in toks.items()}
    t2["sum"][..., 2:] = torch.randn_like(t2["sum"][..., 2:])
    for k in ("prev", "meas", "cand"):
        if k in t2:
            t2[k] = torch.randn_like(t2[k])
    with torch.no_grad():
        assert torch.allclose(agent.actor.forward_seq(toks), agent.actor.forward_seq(t2), atol=1e-6)
    # fine-tuning reopens every input: the gradient hook is removed after cloning
    lin = agent.actor.body[0] if kind == "ff_summary" else agent.actor.inp[0]
    agent.update(*agent.rollout(henv, genes, [32, 33]))
    assert float(lin.weight[:, 2:].detach().abs().sum()) > 0


def test_frozen_evaluation_matches_greedy_rollout(small):
    henv, genes = _henv(small)
    agent = _agent(henv, genes, "gru_rich", seed=6)
    _, A, R, _ = agent.rollout(henv, genes, [40, 41, 42], greedy=True)
    df = vec.evaluate(agent, henv, [40, 41, 42], genes, "val", "y", batch=2)   # two chunks: hidden reset per chunk
    acts = df[df.t > 0].sort_values(["pool_seed", "t"]).action.to_numpy().reshape(3, T).T
    assert np.array_equal(acts, A.numpy())
    rew = df[df.t > 0].sort_values(["pool_seed", "t"]).reward.to_numpy().reshape(3, T).T
    assert np.allclose(rew, R.numpy(), atol=1e-6)


# ----- R005: persisted preprocessing, ledger hard stop, auditable diagnostic (inference-only, no training) -------
def _pre_args(small, henv):
    X, y = small
    return (henv.core.Xg, henv.core.y, np.arange(300), np.zeros(32, np.float32), np.ones(32, np.float32), ACTIONS)


def test_preproc_persist_roundtrip(small, tmp_path):
    henv, genes = _henv(small)
    args = _pre_args(small, henv)
    pre = hist.fit_preproc(*args)
    torch.save(pre, tmp_path / "pre.pt")
    pre2 = torch.load(tmp_path / "pre.pt", weights_only=False)
    hist.check_preproc(pre2, *args)                                     # same data/config: accepted
    Z1, Z2 = hist.apply_preproc(pre, henv.core.Xg), hist.apply_preproc(pre2, henv.core.Xg)
    assert torch.equal(Z1, Z2) and pre2["preproc_id"] == pre["preproc_id"]
    h1 = hist.HistEnv(henv.env, Z1, pre["s_y"], preproc_id=pre["preproc_id"])
    h2 = hist.HistEnv(henv.env, Z2, pre2["s_y"], preproc_id=pre2["preproc_id"])
    t1, t2 = h1.reset([3], genes), h2.reset([3], genes)
    assert all(torch.equal(t1[k], t2[k]) for k in t1)
    ag = hist.SeqAgent("gru_rich", 8, 32, seed=0)
    ag.preproc_id = pre["preproc_id"]
    ag.save(tmp_path / "p.pt")
    ag2 = hist.SeqAgent("gru_rich", 8, 32, seed=5)
    ag2.preproc_id = pre2["preproc_id"]
    ag2.load(tmp_path / "p.pt")
    one = hist.slice_tokens(hist.stack_tokens([t1]), 0)
    with torch.no_grad():
        assert torch.equal(ag.actor.step(one, None)[0], ag2.actor.step(one, None)[0])
    assert torch.allclose(Z1, hist.fit_projection(henv.core.Xg, np.arange(300)), atol=1e-5)


def test_preproc_mismatch_rejected(small, tmp_path):
    henv, genes = _henv(small)
    Xg, y, tr, m, s, acts = _pre_args(small, henv)
    pre = hist.fit_preproc(Xg, y, tr, m, s, acts)
    for bad in ((Xg * 1.001, y, tr, m, s, acts), (Xg, y, np.arange(299), m, s, acts),
                (Xg, y, tr, m + 1, s, acts), (Xg, y, tr, m, s, acts[::-1]), (Xg, y * 2, tr, m, s, acts)):
        with pytest.raises(ValueError):
            hist.check_preproc(pre, *bad)
    ag = hist.SeqAgent("ff_summary", 8, 32)
    ag.preproc_id = pre["preproc_id"]
    ag.save(tmp_path / "p.pt")
    other = hist.SeqAgent("ff_summary", 8, 32)
    other.preproc_id = "different"
    with pytest.raises(ValueError):
        other.load(tmp_path / "p.pt")


# The ledger hard-stop tests (R006) are in tests/test_tc3_ledger.py.


def test_learnability_audit_outputs():
    import importlib.util
    spec = importlib.util.spec_from_file_location("tc3_learn", "scripts/tc3_learnability.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    r = np.random.default_rng(0)
    rows, feats = [], []
    for k in range(10):
        for rd in mod.ROUNDS:
            rows.append({"campaign": k, "round": rd, **{f"a{a}": float(r.integers(0, 10)) for a in range(8)}})
            feats.append({"campaign": k, "round": rd, "sum": r.normal(size=32), "act": r.normal(size=32),
                          "hist": r.normal(size=mod.H * 41)})
    res, audit, prep = mod.evaluate(pd.DataFrame(rows), feats, n_boot=50)
    assert len(audit) == 4 * 30 and set(audit.predictor) == {"clock", "summary", "history", "history_rich"}
    assert audit.groupby("campaign").fold.nunique().max() == 1           # all rows of a campaign in one fold
    assert len(prep) == 4 * 5 * 2 and "privileged_best_branch" in res


def test_schedule_selection_tie_break(tmp_path):
    import importlib.util
    import json
    spec = importlib.util.spec_from_file_location("tc3_sel", "scripts/tc3_select_schedule.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    for w, b, a in mod.GRID:
        d = tmp_path / f"s{w}_b{b}"
        d.mkdir()
        v = 38.0 if (w, b) in ((1, 2), (2, 1)) else 37.0                 # tie between two later grid entries
        (d / "summary.json").write_text(json.dumps({"incremental_hits_mean": v}))
    sel = mod.main(tmp_path)["selected"]
    assert (sel["switch"], sel["beta"], sel["late_action"]) == (1, 2, 4)   # earliest in grid order wins

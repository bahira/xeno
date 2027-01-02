"""Tests for pure-NumPy DFlash tree decoding, hybrid conv/KV state, and hot-tier vocab head."""

from __future__ import annotations

from pathlib import Path
import sys

import numpy as np
import pytest

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "xeno_py"))

from xeno_py.dflash_tree import (  # noqa: E402
    DraftTree,
    HotTierVocabHead,
    HybridConvKVState,
    TreePromptLookupDrafter,
    ancestor_mask,
    build_dynamic_tree,
    rooflined_tree_k,
    verify_tree_greedy,
    verify_tree_rejection,
)
from xeno_py.hybrid_state import classify_layers  # noqa: E402


def _assert_tree_invariants(tree: DraftTree) -> None:
    k = len(tree)
    assert k >= 1
    assert tree.parents[0] == -1
    assert tree.anc_mask.shape == (k, k)
    assert tree.anc_mask.dtype == np.bool_
    assert np.all(np.diag(tree.anc_mask))
    for i in range(1, k):
        pi = int(tree.parents[i])
        assert 0 <= pi < i
        assert tree.path_probs[i] <= tree.path_probs[pi] + 1e-12
        assert np.isclose(tree.path_probs[i], tree.path_probs[pi] * tree.draft_probs[i], rtol=1e-12, atol=1e-12)
        assert tree.anc_mask[i, pi]
        assert np.all(tree.anc_mask[i, tree.anc_mask[pi]])
        assert int(tree.anc_mask[i].sum()) == int(tree.anc_mask[pi].sum()) + 1
    assert np.array_equal(tree.anc_mask, ancestor_mask(tree.parents))


def test_dynamic_tree_invariants_and_monotone_selection():
    # Branching candidate pool where deep high-prob path beats shallow low-prob branch.
    cand_ids = [10, 20, 30, 40, 21, 22, 23, 31]
    cand_probs = [1.0, 0.70, 0.20, 0.10, 0.80, 0.75, 0.60, 0.90]
    parents = [-1, 0, 0, 0, 1, 4, 5, 2]
    tree = build_dynamic_tree(cand_ids, cand_probs, k=5, parent_indices=parents)
    _assert_tree_invariants(tree)
    assert len(tree) == 5
    # Root(1.0), 20(0.70), 21(0.56), 22(0.42), 23(0.252) must beat 30(0.20) and 40(0.10).
    assert set(tree.token_ids.tolist()) == {10, 20, 21, 22, 23}

    # Tie-breaking with prob == 1.0 must remain strictly connected and topologically ordered.
    tie_tree = build_dynamic_tree(
        [1, 2, 3, 4, 5],
        [1.0, 1.0, 1.0, 1.0, 1.0],
        k=4,
        parent_indices=[-1, 0, 1, 2, 3],
    )
    _assert_tree_invariants(tie_tree)
    assert len(tie_tree) == 4

    # 1D linear chain without parent_indices.
    lin_tree = build_dynamic_tree([5, 6, 7, 8], [1.0, 0.9, 0.8, 0.7], k=3)
    _assert_tree_invariants(lin_tree)
    assert lin_tree.parents.tolist() == [-1, 0, 1]

    # 2D candidate grid [L, B] without parent_indices.
    grid_ids = np.array([[100, 101], [10, 11], [20, 21]], dtype=np.int64)
    grid_probs = np.array([[1.0, 0.0], [0.8, 0.2], [0.9, 0.1]], dtype=np.float64)
    grid_tree = build_dynamic_tree(grid_ids, grid_probs, k=5)
    _assert_tree_invariants(grid_tree)
    assert len(grid_tree) == 5


def test_rooflined_tree_k_profiles():
    k_m5 = rooflined_tree_k(585, 33, 16, 0.85, 4.0, 34)
    k_s26 = rooflined_tree_k(75, 40, 16, 0.85, 4.0, 34)
    k_cpu = rooflined_tree_k(25, 0.25, 8, 0.85, 4.0, 34)
    assert k_m5 == 15
    assert k_s26 == 34
    assert 1 <= k_cpu <= 8
    # Higher compute or lower bandwidth cannot reduce optimal K.
    assert rooflined_tree_k(585, 66, 16, 0.85, 4.0, 34) >= k_m5
    assert rooflined_tree_k(1170, 33, 16, 0.85, 4.0, 34) <= k_m5


def test_verify_tree_greedy_exact_parity_with_ar_oracle():
    rng = np.random.default_rng(42)
    vocab = 32
    for trial in range(50):
        n_cand = int(rng.integers(2, 20))
        cand_ids = rng.integers(0, vocab, size=n_cand)
        cand_probs = rng.uniform(0.05, 1.0, size=n_cand)
        cand_probs[0] = 1.0
        parents = [-1] + [int(rng.integers(0, i)) for i in range(1, n_cand)]
        k = int(rng.integers(1, n_cand + 1))
        tree = build_dynamic_tree(cand_ids, cand_probs, k=k, parent_indices=parents)
        _assert_tree_invariants(tree)

        logits = rng.standard_normal((len(tree), vocab))
        emitted, path = verify_tree_greedy(tree, logits)

        # Independent AR oracle walk from root.
        oracle_emitted = []
        oracle_path = [0]
        cur = 0
        children = tree.children_map()
        while True:
            pred = int(np.argmax(logits[cur]))
            oracle_emitted.append(pred)
            hit = None
            for c in children[cur]:
                if int(tree.token_ids[c]) == pred:
                    hit = c
                    break
            if hit is None:
                break
            oracle_path.append(hit)
            cur = hit

        assert emitted == oracle_emitted
        assert path == oracle_path
        assert len(emitted) == len(path)
        assert path[0] == 0
        # Verify emitted tokens match accepted nodes after root.
        for tok, node in zip(emitted[:-1], path[1:]):
            assert tok == int(tree.token_ids[node])


def test_verify_tree_rejection_branching_siblings_tvd():
    rng = np.random.default_rng(123)
    vocab = 6
    target_row = np.array([0.30, 0.25, 0.20, 0.12, 0.08, 0.05], dtype=np.float64)
    # Root 0 with 3 branching siblings proposing tokens 0, 1, 2 (intentionally mismatched weights).
    tree = build_dynamic_tree(
        cand_ids=[5, 0, 1, 2],
        cand_probs=[1.0, 0.50, 0.15, 0.30],
        k=4,
        parent_indices=[-1, 0, 0, 0],
    )
    target_probs = np.tile(target_row, (len(tree), 1))

    n_trials = 30_000
    counts = np.zeros(vocab, dtype=np.int64)
    for _ in range(n_trials):
        emitted, path = verify_tree_rejection(tree, target_probs, rng)
        assert len(emitted) == len(path)
        assert path[0] == 0
        counts[emitted[0]] += 1

    emp = counts / float(n_trials)
    tvd = 0.5 * float(np.sum(np.abs(emp - target_row)))
    assert tvd < 0.015, f"branching siblings TVD too high: {tvd:.5f}"


def test_verify_tree_rejection_multilevel_tvd_and_edge_cases():
    rng = np.random.default_rng(456)
    vocab = 5
    # Root 0 -> children {1 (tok 0), 2 (tok 1)}; node 1 -> children {3 (tok 2), 4 (tok 3)}.
    tree = build_dynamic_tree(
        cand_ids=[4, 0, 1, 2, 3],
        cand_probs=[1.0, 0.60, 0.30, 0.45, 0.40],
        k=5,
        parent_indices=[-1, 0, 0, 1, 1],
    )
    target_probs = np.array(
        [
            [0.45, 0.25, 0.10, 0.10, 0.10],  # node 0
            [0.10, 0.15, 0.35, 0.25, 0.15],  # node 1
            [0.20, 0.20, 0.20, 0.20, 0.20],  # node 2
            [0.05, 0.05, 0.10, 0.50, 0.30],  # node 3
            [0.30, 0.30, 0.10, 0.10, 0.20],  # node 4
        ],
        dtype=np.float64,
    )

    n_trials = 30_000
    c_root = np.zeros(vocab, dtype=np.int64)
    c_node1 = np.zeros(vocab, dtype=np.int64)
    n_node1 = 0
    for _ in range(n_trials):
        emitted, path = verify_tree_rejection(tree, target_probs, rng)
        assert len(emitted) == len(path)
        c_root[emitted[0]] += 1
        if len(path) >= 2 and path[1] == 1:
            c_node1[emitted[1]] += 1
            n_node1 += 1

    tvd_root = 0.5 * float(np.sum(np.abs(c_root / float(n_trials) - target_probs[0])))
    assert tvd_root < 0.015, f"multi-level root TVD too high: {tvd_root:.5f}"
    assert n_node1 > 10_000
    tvd_node1 = 0.5 * float(np.sum(np.abs(c_node1 / float(n_node1) - target_probs[1])))
    assert tvd_node1 < 0.015, f"multi-level node-1 conditional TVD too high: {tvd_node1:.5f}"

    # Zero-sum row edge case and duplicate sibling tokens must stay exact/finite.
    zero_probs = np.zeros((len(tree), vocab), dtype=np.float64)
    em_z, path_z = verify_tree_rejection(tree, zero_probs, rng)
    assert len(em_z) == len(path_z) and 0 <= em_z[0] < vocab

    dup_tree = build_dynamic_tree([4, 0, 0], [1.0, 0.2, 0.3], k=3, parent_indices=[-1, 0, 0])
    dup_probs = np.tile(np.array([0.6, 0.2, 0.2, 0.0, 0.0]), (3, 1))
    dup_counts = np.zeros(vocab, dtype=np.int64)
    for _ in range(10_000):
        em_d, _ = verify_tree_rejection(dup_tree, dup_probs, rng)
        dup_counts[em_d[0]] += 1
    tvd_dup = 0.5 * float(np.sum(np.abs(dup_counts / 10_000.0 - dup_probs[0])))
    assert tvd_dup < 0.02


def test_tree_prompt_lookup_drafter_parity_and_branching_gain():
    # Branching repetitive corpus: prefix [1, 2, 3] leads equally to 3 distinct multi-token suffixes.
    pattern_a = [1, 2, 3, 10, 11, 12, 13]
    pattern_b = [1, 2, 3, 20, 21, 22, 23]
    pattern_c = [1, 2, 3, 30, 31, 32, 33]
    prompt = pattern_a + pattern_b + pattern_c + pattern_a + pattern_b + pattern_c
    # Target continues cycling through all three branches.
    continuation = pattern_a + pattern_b + pattern_c + pattern_a + pattern_b + pattern_c
    full_seq = prompt + continuation
    vocab = 40

    def oracle_logits(tree: DraftTree, prefix_len: int) -> np.ndarray:
        """Exact deterministic logits following full_seq along any matching path."""
        k = len(tree)
        logits = np.full((k, vocab), -10.0, dtype=np.float64)
        depths = tree.depths()
        for i in range(k):
            pos = prefix_len + int(depths[i])
            nxt = full_seq[pos] if pos < len(full_seq) else 0
            logits[i, nxt] = 10.0
        return logits

    def run_drafter(drafter: TreePromptLookupDrafter, k: int):
        pos = len(prompt)
        generated = []
        passes = 0
        total_emitted = 0
        while len(generated) < len(continuation):
            ctx = full_seq[:pos]
            tree = drafter.draft(ctx, k=k)
            _assert_tree_invariants(tree)
            logits = oracle_logits(tree, pos)
            emitted, _ = verify_tree_greedy(tree, logits)
            need = len(continuation) - len(generated)
            step = emitted[:need]
            generated.extend(step)
            pos += len(step)
            total_emitted += len(step)
            passes += 1
        assert generated == continuation
        return total_emitted / float(passes)

    tree_drafter = TreePromptLookupDrafter(max_ngram=3, max_branches=4, max_depth=6)
    linear_drafter = TreePromptLookupDrafter(max_ngram=3, max_branches=1, max_depth=6)
    tree_acc = run_drafter(tree_drafter, k=16)
    lin_acc = run_drafter(linear_drafter, k=16)
    assert tree_acc > lin_acc, f"expected tree ({tree_acc:.2f}) > linear ({lin_acc:.2f}) accepted/pass"


def test_hybrid_conv_kv_state_rollback_and_zero_sibling_leakage():
    cfg = {
        "layer_types": ["conv", "full_attention", "sliding_attention", "conv"],
        "hidden_size": 8,
        "num_key_value_heads": 2,
        "head_dim": 4,
        "conv_L_cache": 3,
        "sliding_window": 4,
    }
    lay = classify_layers(cfg)
    assert lay["conv"] == [0, 3] and lay["full_attention"] == [1] and lay["sliding_attention"] == [2]

    rng = np.random.default_rng(7)
    conv_w = {
        l: rng.standard_normal((cfg["conv_L_cache"], cfg["hidden_size"]))
        for l in lay["conv"]
    }
    state = HybridConvKVState(cfg, dtype=np.float64)

    prefix_x = {l: [] for l in lay["conv"]}
    prefix_kv = {l: ([], []) for l in lay["full_attention"] + lay["sliding_attention"]}

    # Run 3 speculative tree steps across sliding window rollover (length > 4).
    for step in range(3):
        tree = build_dynamic_tree(
            cand_ids=[0, 1, 2, 3, 4, 5],
            cand_probs=[1.0, 0.8, 0.7, 0.6, 0.5, 0.4],
            k=6,
            parent_indices=[-1, 0, 0, 1, 2, 3],
        )
        tree_x = {l: rng.standard_normal((len(tree), cfg["hidden_size"])) for l in lay["conv"]}
        tree_q = {
            l: rng.standard_normal((len(tree), 4, cfg["head_dim"]))  # GQA: 4 Q heads, 2 KV heads
            for l in lay["full_attention"] + lay["sliding_attention"]
        }
        tree_kv = {
            l: (
                rng.standard_normal((len(tree), cfg["num_key_value_heads"], cfg["head_dim"])),
                rng.standard_normal((len(tree), cfg["num_key_value_heads"], cfg["head_dim"])),
            )
            for l in lay["full_attention"] + lay["sliding_attention"]
        }

        # Sibling leakage test: perturb non-ancestors of accepted branch [0, 1, 3, 5] (nodes 2 and 4).
        accepted_path = [0, 1, 3, 5]
        siblings = [2, 4]
        tree_x_pert = {l: v.copy() for l, v in tree_x.items()}
        tree_kv_pert = {l: (k.copy(), v.copy()) for l, (k, v) in tree_kv.items()}
        for s in siblings:
            for l in lay["conv"]:
                tree_x_pert[l][s] += 100.0
            for l in lay["full_attention"] + lay["sliding_attention"]:
                tree_kv_pert[l][0][s] += 100.0
                tree_kv_pert[l][1][s] -= 100.0

        for l in lay["conv"]:
            y_base = state.conv_tree_step(l, tree_x[l], conv_w[l], tree)
            y_pert = state.conv_tree_step(l, tree_x_pert[l], conv_w[l], tree)
            assert float(np.max(np.abs(y_base[accepted_path] - y_pert[accepted_path]))) == 0.0

        for l in lay["full_attention"] + lay["sliding_attention"]:
            y_base = state.attn_tree_step(l, tree_q[l], tree_kv[l][0], tree_kv[l][1], tree)
            y_pert = state.attn_tree_step(l, tree_q[l], tree_kv_pert[l][0], tree_kv_pert[l][1], tree)
            assert float(np.max(np.abs(y_base[accepted_path] - y_pert[accepted_path]))) == 0.0

        state.commit_branch(accepted_path, tree_x_by_layer=tree_x, kv_by_layer=tree_kv)
        for l in lay["conv"]:
            prefix_x[l].append(tree_x[l][accepted_path])
        for l in lay["full_attention"] + lay["sliding_attention"]:
            prefix_kv[l][0].append(tree_kv[l][0][accepted_path])
            prefix_kv[l][1].append(tree_kv[l][1][accepted_path])

    full_x = {l: np.concatenate(prefix_x[l], axis=0) for l in lay["conv"]}
    full_kv = {
        l: (np.concatenate(prefix_kv[l][0], axis=0), np.concatenate(prefix_kv[l][1], axis=0))
        for l in lay["full_attention"] + lay["sliding_attention"]
    }
    x_probe = {l: rng.standard_normal((3, cfg["hidden_size"])) for l in lay["conv"]}
    q_probe = {
        l: rng.standard_normal((3, 4, cfg["head_dim"]))
        for l in lay["full_attention"] + lay["sliding_attention"]
    }
    report = state.verify_against_fresh_prefix(
        prefix_x_by_layer=full_x,
        prefix_kv_by_layer=full_kv,
        conv_weights=conv_w,
        x_probe_by_layer=x_probe,
        q_probe_by_layer=q_probe,
        atol=1e-6,
    )
    assert report["ok"], report
    assert report["max_abs_diff"] <= 1e-6


def test_hot_tier_vocab_head_exactness_pruning_and_fwht():
    rng = np.random.default_rng(99)
    vocab, dim, hot_size = 512, 30, 128  # Non-power-of-2 dim tests FWHT padding too.
    W = rng.standard_normal((vocab, dim))
    # Create varied row norms in the cold tail so Cauchy-Schwarz prunes substantially.
    freq_order = rng.permutation(vocab)
    cold_tokens = freq_order[hot_size:]
    scales = np.exp(rng.uniform(-2.0, 0.2, size=len(cold_tokens)))
    W[cold_tokens] *= scales[:, None]

    # Force a specific cold token to dominate one query.
    forced_cold = int(cold_tokens[-1])
    W[forced_cold] = rng.standard_normal(dim)
    W[forced_cold] /= np.linalg.norm(W[forced_cold])
    W[forced_cold] *= 20.0

    for use_fwht in (False, True):
        head = HotTierVocabHead(W, freq_order=freq_order, hot_size=hot_size, use_fwht=use_fwht)
        # Bijection checks.
        assert np.array_equal(head.orig_to_hot[head.hot_to_orig], np.arange(vocab))
        assert np.array_equal(head.hot_to_orig[head.orig_to_hot], np.arange(vocab))

        if use_fwht:
            a = rng.standard_normal(dim)
            b = rng.standard_normal(dim)
            assert np.isclose(np.dot(head.rotate(a), head.rotate(b)), np.dot(a, b), rtol=1e-10, atol=1e-10)

        misses = 0
        total_pruned = 0
        saw_cold_winner = False
        for i in range(100):
            if i == 0:
                x = W[forced_cold] / np.linalg.norm(W[forced_cold])
            else:
                x = rng.standard_normal(dim)
            draft = head.draft_logits(x)
            assert draft.shape == (hot_size,)

            full_scores = W @ x
            exact_id = int(np.argmax(full_scores))
            got_id, got_score, stats = head.target_argmax_exact(x)
            if got_id != exact_id:
                misses += 1
            assert np.isclose(got_score, float(full_scores[exact_id]), rtol=1e-9, atol=1e-9)
            total_pruned += int(stats["cold_pruned"])
            if stats["winner_in_cold"]:
                saw_cold_winner = True

        assert misses == 0
        assert saw_cold_winner
        assert total_pruned > 0


def test_select_selector_dtype_thresholds():
    from xeno_py.dflash_tree import select_selector_dtype

    assert select_selector_dtype(8.0, is_uma=False) == "q4_0"
    assert select_selector_dtype(12.0, is_uma=False) == "q4_0"
    assert select_selector_dtype(16.0, is_uma=False) == "bf16"
    assert select_selector_dtype(32.0, is_uma=False) == "bf16"
    assert select_selector_dtype(8.0, is_uma=True) == "bf16"
    assert select_selector_dtype(16.0, is_uma=True) == "bf16"


def test_suffix_automaton_drafter_scaling_match_and_reset():
    import time
    from xeno_py.dflash_tree import SuffixAutomatonDrafter

    rng = np.random.default_rng(17)
    pattern = [10, 20, 30, 40, 50, 60, 70, 80]
    ctx = rng.integers(100, 140, size=16384, dtype=np.int64).tolist()
    ctx[4000:4008] = pattern
    ctx[-5:] = pattern[:5]

    sam = SuffixAutomatonDrafter(max_branches=3, max_depth=6)
    t0 = time.perf_counter()
    sam.extend_many(ctx)
    dt = time.perf_counter() - t0
    assert dt < 0.5, f"SAM extend_many took {dt:.3f}s (expected < 0.5s)"

    mlen, _ = sam.longest_suffix_match(pattern[:5])
    assert mlen == 5

    tree = sam.draft_tree(ctx, k=10, max_depth=4)
    assert tree.token_ids.size >= 2
    assert int(tree.parents[0]) == -1
    assert np.all(tree.parents[1:] < np.arange(1, tree.token_ids.size))
    # First continuation after [10..50] must propose 60.
    depth1 = tree.token_ids[tree.parents == 0].tolist()
    assert 60 in depth1

    sam.reset()
    assert sam.longest_suffix_match(pattern[:5]) == (0, -1)
    empty_tree = sam.draft_tree(ctx, k=8)
    assert empty_tree.token_ids.size == 0
    print(f"sam_16k_build_ms={dt * 1000.0:.2f} match_len={mlen}")


def test_hybrid_dflash_sam_drafter_boosts_repeated_spans():
    from xeno_py.dflash_tree import HybridDFlashSAMDrafter, SuffixAutomatonDrafter, verify_tree_greedy

    repeated = [1, 2, 3, 4, 5, 6, 7, 8]
    ctx = [90, 91] + repeated + [92, 93, 1, 2, 3]
    sam = SuffixAutomatonDrafter(max_branches=2, max_depth=5)
    sam.extend_many(ctx)
    hybrid = HybridDFlashSAMDrafter(sam=sam, blend_weight=0.70)

    # Neural drafter is wrong on the continuation (proposes 200+ instead of [4,5,6,7,8]).
    neural_ids = np.array([[200, 201], [202, 203], [204, 205], [206, 207]], dtype=np.int64)
    neural_probs = np.array([[0.6, 0.4], [0.6, 0.4], [0.6, 0.4], [0.6, 0.4]], dtype=np.float64)

    tree = hybrid.draft_hybrid_tree(ctx, neural_ids, neural_probs, k=8)
    assert int(tree.parents[0]) == -1
    assert np.all(tree.parents[1:] < np.arange(1, tree.token_ids.size))
    assert np.all(tree.path_probs[1:] <= tree.path_probs[tree.parents[1:]] + 1e-12)

    # Ground-truth continuation follows repeated span [4, 5, 6, 7, 8].
    vocab = 256
    target_logits = np.full((tree.token_ids.size, vocab), -10.0, dtype=np.float64)
    expected_seq = [4, 5, 6, 7, 8]
    # Point each matched node to the next token in expected_seq.
    for i in range(tree.token_ids.size):
        if i == 0:
            target_logits[i, expected_seq[0]] = 10.0
        else:
            tok = int(tree.token_ids[i])
            if tok in expected_seq:
                pos = expected_seq.index(tok)
                if pos + 1 < len(expected_seq):
                    target_logits[i, expected_seq[pos + 1]] = 10.0

    emitted, path = verify_tree_greedy(tree, target_logits)
    assert len(emitted) >= 4
    assert emitted[: len(expected_seq)] == expected_seq[: len(emitted)]
    assert path[0] == 0
    print(f"hybrid_sam_emitted={len(emitted)} tokens={emitted}")


def test_adaptive_spec_budget_and_modes():
    from xeno_py.dflash_tree import AdaptiveSpecBudget

    b = AdaptiveSpecBudget(k_min=1, k_max=8, k_init=4, ema_alpha=0.25, min_accept_floor=0.15, step_cap=2, t_base_us=100.0, t_per_tok_us=12.0)
    k1 = b.update(4, 4, verify_ms=0.148, draft_ms=0.005)
    assert 4 <= k1 <= 6
    for _ in range(20):
        b.update(b.k_current, b.k_current, verify_ms=(100.0 + 12.0 * b.k_current) / 1000.0, draft_ms=0.005)
    assert b.k_current == 8
    assert b.p_ema > 0.98

    # Circuit-breaker on low acceptance.
    for _ in range(25):
        b.update(b.k_current, 0, verify_ms=(100.0 + 12.0 * b.k_current) / 1000.0, draft_ms=0.005)
    assert b.k_current == 1
    assert b.p_ema < 0.15

    # Fixed and off modes.
    bf = AdaptiveSpecBudget(k_min=1, k_max=8, k_init=3, mode="fixed")
    assert bf.update(3, 3, verify_ms=0.15) == 3
    bo = AdaptiveSpecBudget(k_min=1, k_max=8, k_init=3, mode="off")
    assert bo.update(0, 0, verify_ms=0.10) == 0

    # Exact 200-round mixed-regime trace (compared against C99 test_adaptive_spec_budget).
    t = AdaptiveSpecBudget(k_min=1, k_max=12, k_init=4, ema_alpha=0.20, min_accept_floor=0.15, step_cap=2, t_base_us=120.0, t_per_tok_us=10.0)
    h = 2166136261
    k_sum = 0
    for r in range(200):
        prop = t.k_current
        if r < 60:
            acc = (prop - 1) if (r % 10 == 0 and prop > 0) else prop
        elif r < 120:
            acc = prop // 3
        else:
            acc = 0 if (r % 7 == 0) else ((prop * 4) // 5)
        v_ms = (120.0 + (10.0 + float(r % 3)) * float(prop)) / 1000.0
        d_ms = (8.0 + float(r % 4)) / 1000.0
        kn = t.update(prop, acc, verify_ms=v_ms, draft_ms=d_ms)
        assert 1 <= kn <= 12
        h = ((h ^ kn) * 16777619) & 0xFFFFFFFF
        k_sum += kn
    m = t.metrics()
    assert m["spec_seq_rounds_total"] == 200.0
    assert m["tokens_per_round"] == 1.0 + m["accepted_per_round"]
    print(f"py_adaptive_trace: k_final={t.k_current} p_ema={t.p_ema:.6f} t_per_tok_us={t.t_per_tok_us:.6f} k_sum={k_sum} fnv={h:08x}")


def test_hybrid_conv_kv_chunk_grid_invariance():
    from xeno_py.dflash_tree import HybridConvKVState, build_dynamic_tree

    rng = np.random.default_rng(829)
    T = 16
    D = 12
    L_cache = 4
    n_heads = 2
    head_dim = 6
    cfg = {
        "num_hidden_layers": 2,
        "layer_types": ["conv", "full_attention"],
        "hidden_size": D,
        "conv_L_cache": L_cache,
        "num_attention_heads": n_heads,
        "num_key_value_heads": n_heads,
        "head_dim": head_dim,
    }
    x_seq = rng.standard_normal((T, D), dtype=np.float64)
    w_conv = rng.standard_normal((L_cache, D), dtype=np.float64) * 0.25
    q_seq = rng.standard_normal((T, n_heads, head_dim), dtype=np.float64)
    k_seq = rng.standard_normal((T, n_heads, head_dim), dtype=np.float64)
    v_seq = rng.standard_normal((T, n_heads, head_dim), dtype=np.float64)

    def run_grid(chunk: int):
        st = HybridConvKVState(cfg, dtype=np.float64)
        conv_outs = []
        attn_outs = []
        for s in range(0, T, chunk):
            e = min(T, s + chunk)
            n = e - s
            # Linear chain tree of length n: node i has parent i-1.
            parents = [-1] + list(range(n - 1))
            tree = build_dynamic_tree(
                cand_ids=list(range(n)),
                cand_probs=[1.0] * n,
                k=n,
                parent_indices=parents,
            )
            co = st.conv_tree_step(0, x_seq[s:e], w_conv, tree)
            ao = st.attn_tree_step(1, q_seq[s:e], k_seq[s:e], v_seq[s:e], tree)
            st.commit_branch(
                list(range(n)),
                tree_x_by_layer={0: x_seq[s:e]},
                kv_by_layer={1: (k_seq[s:e], v_seq[s:e])},
            )
            conv_outs.append(co)
            attn_outs.append(ao)
        return np.concatenate(conv_outs, axis=0), np.concatenate(attn_outs, axis=0)

    ref_conv, ref_attn = run_grid(16)
    max_conv_err = 0.0
    max_attn_err = 0.0
    for chunk in (1, 4, 8):
        c_out, a_out = run_grid(chunk)
        ce = float(np.max(np.abs(c_out - ref_conv)))
        ae = float(np.max(np.abs(a_out - ref_attn)))
        max_conv_err = max(max_conv_err, ce)
        max_attn_err = max(max_attn_err, ae)
        assert ce < 1e-12, f"conv chunk={chunk} max_abs_err={ce}"
        assert ae < 1e-12, f"attn chunk={chunk} max_abs_err={ae}"
    print(f"chunk_grid_invariance: max_conv_err={max_conv_err:.3e} max_attn_err={max_attn_err:.3e}")


def test_survival_stop_model_json_roundtrip_and_hostile_rejections():
    import json
    from xeno_py.dflash_tree import (
        STOP_MAX_POS,
        STOP_N_FEAT,
        SurvivalStopModel,
        survival_predict,
    )

    default_m = SurvivalStopModel.default()
    assert default_m.blend == 0.0
    assert len(default_m.weights) == STOP_MAX_POS
    assert all(len(r) == STOP_N_FEAT for r in default_m.weights)
    assert len(default_m.bias) == STOP_MAX_POS

    # Uncalibrated default gracefully equals clamped q_base.
    conf = [0.95, 0.80, 0.50]
    for qb, exp in [(0.73, 0.73), (0.0, 0.0), (1.0, 1.0), (-0.4, 0.0), (1.6, 1.0), (float("nan"), 0.5)]:
        got = survival_predict(default_m, 1, conf, None, len(conf), 0.6, qb, 0.8, 40, 0.95)
        assert got == exp

    raw_def = default_m.to_json()
    re_def = SurvivalStopModel.from_json(raw_def)
    assert re_def == default_m

    # Calibrated non-trivial round-trip (also bytes input).
    weights = [[0.01 * (r * STOP_N_FEAT + c - 20) for c in range(STOP_N_FEAT)] for r in range(STOP_MAX_POS)]
    bias = [-0.3, -0.1, 0.0, 0.2, 0.4]
    cal = SurvivalStopModel(
        weights=weights,
        bias=bias,
        blend=0.65,
        q_prior=0.58,
        q_decay_tau=12.5,
        temp_floor=0.65,
        top_k_scale=1.15,
    )
    assert SurvivalStopModel.from_json(cal.to_json().encode("utf-8")) == cal

    base = json.loads(cal.to_json())
    hostile_dicts = []

    def _mutate(**kwargs):
        d = json.loads(json.dumps(base))
        d.update(kwargs)
        hostile_dicts.append(json.dumps(d))

    # Wrong dims.
    _mutate(weights=weights[:-1])
    _mutate(weights=weights + [[0.0] * STOP_N_FEAT])
    _mutate(weights=[row[:-1] for row in weights])
    _mutate(weights=[row + [0.0] for row in weights])
    _mutate(bias=bias[:-1])
    _mutate(bias=bias + [0.0])

    # Out-of-range scalars.
    _mutate(blend=1.5)
    _mutate(blend=-0.01)
    _mutate(q_prior=1.01)
    _mutate(q_prior=-0.1)
    _mutate(q_decay_tau=-1.0)
    _mutate(temp_floor=-0.05)
    _mutate(top_k_scale=0.0)
    _mutate(top_k_scale=-1.0)

    # Bool-as-number rejections.
    _mutate(blend=True)
    _mutate(q_prior=False)
    bad_w_bool = json.loads(json.dumps(weights))
    bad_w_bool[2][3] = True
    _mutate(weights=bad_w_bool)
    bad_b_bool = list(bias)
    bad_b_bool[1] = False
    _mutate(bias=bad_b_bool)

    # Missing / extra keys.
    missing_d = dict(base)
    del missing_d["blend"]
    hostile_dicts.append(json.dumps(missing_d))
    extra_d = dict(base)
    extra_d["unknown_field"] = 1.0
    hostile_dicts.append(json.dumps(extra_d))

    # Non-finite JSON constants, malformed JSON, non-object root.
    hostile_raw = hostile_dicts + [
        cal.to_json().replace('"blend": 0.65', '"blend": NaN'),
        cal.to_json().replace('"blend": 0.65', '"blend": Infinity'),
        cal.to_json().replace('"blend": 0.65', '"blend": -Infinity'),
        "{not valid json",
        "[1, 2, 3]",
        '"hello"',
        "null",
    ]
    for bad in hostile_raw:
        with pytest.raises(ValueError):
            SurvivalStopModel.from_json(bad)

    with pytest.raises(ValueError):
        SurvivalStopModel.from_json(12345)  # type: ignore[arg-type]


def test_survival_stop_q_age_and_regime_temp_c99_parity():
    import json
    import shutil
    import subprocess
    import tempfile
    from xeno_py.dflash_tree import (
        STOP_MAX_POS,
        STOP_N_FEAT,
        SurvivalStopModel,
        q_age_relax,
        regime_draft_temp,
        survival_choose_depth,
        survival_predict,
    )

    gcc = shutil.which("gcc")
    if gcc is None:
        pytest.skip("gcc not installed")

    rng = np.random.default_rng(2026)
    weights = rng.normal(0.0, 0.35, size=(STOP_MAX_POS, STOP_N_FEAT)).tolist()
    bias = rng.normal(0.0, 0.4, size=(STOP_MAX_POS,)).tolist()
    model = SurvivalStopModel(
        weights=weights,
        bias=bias,
        blend=0.65,
        q_prior=0.55,
        q_decay_tau=16.0,
        temp_floor=0.70,
        top_k_scale=1.12,
    )
    ext_model = SurvivalStopModel(
        weights=[[0.0] * STOP_N_FEAT for _ in range(STOP_MAX_POS)],
        bias=[100.0, -100.0, 20.0, -20.0, 0.0],
        blend=1.0,
        q_prior=0.55,
        q_decay_tau=16.0,
        temp_floor=0.70,
        top_k_scale=1.0,
    )

    q_age_cases = [
        (0.90, 0.55, 0, 16.0),
        (0.90, 0.55, 1, 16.0),
        (0.90, 0.55, 8, 16.0),
        (0.15, 0.60, 24, 10.0),
        (0.80, 0.55, 50, 0.0),
        (0.80, 0.55, 50, -4.0),
        (0.80, 0.55, 50, float("inf")),
        (0.80, 0.55, 50, float("nan")),
        (float("nan"), 0.52, 7, 16.0),
        (float("nan"), float("nan"), 7, 16.0),
        (1.7, -0.3, 0, 16.0),
        (1.7, -0.3, 500, 16.0),
    ]
    temp_cases = [
        (0.0, 40, 0.70, 0.85),
        (-0.5, 40, 0.70, 0.85),
        (float("nan"), 40, 0.70, 0.85),
        (float("-inf"), 40, 0.70, 0.85),
        (0.5, 0, 0.70, 1.5),
        (1.0, 0, 0.70, 1.5),
        (1.0, 40, 0.70, 1.25),
        (0.5, 40, 0.70, 1.1),
        (0.4, 40, -1.0, -2.0),
        (0.4, 40, float("nan"), float("inf")),
    ]

    conf_curves = [
        [0.98, 0.96, 0.94, 0.90, 0.85, 0.80, 0.75],
        [0.99, 0.50, 0.20, 0.10, 0.05],
        [0.0, 1.0, float("nan"), -0.5, 1.5],
        [0.70, 0.72, 0.68],
    ]
    margin_curves = [
        [2.5, 2.0, 1.5, 1.2, 0.4, -0.5, float("nan")],
        None,
        [0.0, 3.2, float("inf"), -1.0, 0.7],
        [0.5, 0.6, 0.4],
    ]
    predict_cases = [
        # (model_id: 0=cal, 1=ext, 2=default, 3=null, curve_idx, step_j, q_ema, q_base, temp, top_k, top_p)
        (0, 0, 0, 0.85, 0.70, 0.6, 20, 0.90),
        (0, 0, 1, 0.85, 0.70, 0.6, 20, 0.90),
        (0, 0, 4, 0.85, 0.70, 0.6, 20, 0.90),
        (0, 0, 6, 0.85, 0.70, 6.5, 0, 1.20),
        (0, 1, 2, 0.40, 0.55, -1.0, 50, -0.10),
        (0, 2, 2, float("nan"), 0.50, float("nan"), 10, float("nan")),
        (0, 2, 4, 0.0, 1.0, 0.9, 1, 0.95),
        (1, 0, 0, 0.5, 0.5, 0.0, 0, 1.0),
        (1, 0, 1, 0.5, 0.5, 0.0, 0, 1.0),
        (2, 0, 2, 0.8, 0.73, 0.7, 32, 0.9),
        (3, 0, 2, 0.8, 0.42, 0.7, 32, 0.9),
        (0, 3, 5, 0.6, 0.61, 0.5, 16, 0.9),  # step_j >= n_steps guard
    ]
    depth_cases = [
        (0, 0, 0.85, 0.70, 0.6, 20, 0.90, 100.0, 12.0),
        (0, 1, 0.55, 0.45, 0.8, 40, 0.95, 120.0, 18.0),
        (0, 2, 0.30, 0.35, 1.0, 0, 1.0, 80.0, 35.0),
        (2, 0, 0.90, 0.05, 0.6, 20, 0.90, 100.0, 40.0),
        (3, 3, 0.70, 0.70, 0.5, 10, 0.90, 100.0, 10.0),
    ]

    def _c_dbl(v: float) -> str:
        if np.isnan(v):
            return "NAN"
        if np.isinf(v):
            return "INFINITY" if v > 0 else "-INFINITY"
        return repr(float(v))

    def _c_arr(name: str, vals: list[float]) -> str:
        return f"static const double {name}[] = {{{', '.join(_c_dbl(v) for v in vals)}}};"

    c_lines = [
        "#include <math.h>",
        "#include <stdint.h>",
        "#include <stdio.h>",
        '#include "xeno_dflash_tree.h"',
        "int main(void) {",
        "    XenoSurvivalStopModel m_cal;",
        "    xeno_df_stop_model_init_default(&m_cal);",
        f"    m_cal.blend = {_c_dbl(model.blend)};",
        f"    m_cal.q_prior = {_c_dbl(model.q_prior)};",
        f"    m_cal.q_decay_tau = {_c_dbl(model.q_decay_tau)};",
        f"    m_cal.temp_floor = {_c_dbl(model.temp_floor)};",
        f"    m_cal.top_k_scale = {_c_dbl(model.top_k_scale)};",
    ]
    for r in range(STOP_MAX_POS):
        c_lines.append(f"    m_cal.bias[{r}] = {_c_dbl(bias[r])};")
        for col in range(STOP_N_FEAT):
            c_lines.append(f"    m_cal.weights[{r}][{col}] = {_c_dbl(weights[r][col])};")
    c_lines += [
        "    XenoSurvivalStopModel m_ext;",
        "    xeno_df_stop_model_init_default(&m_ext);",
        "    m_ext.blend = 1.0;",
    ]
    for r in range(STOP_MAX_POS):
        c_lines.append(f"    m_ext.bias[{r}] = {_c_dbl(ext_model.bias[r])};")
    c_lines += [
        "    XenoSurvivalStopModel m_def;",
        "    xeno_df_stop_model_init_default(&m_def);",
        "    const XenoSurvivalStopModel *models[4] = {&m_cal, &m_ext, &m_def, NULL};",
    ]
    for idx, curve in enumerate(conf_curves):
        c_lines.append(f"    {_c_arr(f'conf_{idx}', curve)}")
    for idx, mc in enumerate(margin_curves):
        if mc is not None:
            c_lines.append(f"    {_c_arr(f'marg_{idx}', mc)}")
    c_lines.append("    printf(\"{\\\"q_age\\\":[\");")
    for i, (qe, qp, rs, tau) in enumerate(q_age_cases):
        sep = "," if i else ""
        c_lines.append(
            f"    printf(\"{sep}%.17g\", xeno_df_q_age_relax({_c_dbl(qe)}, {_c_dbl(qp)}, {rs}u, {_c_dbl(tau)}));"
        )
    c_lines.append("    printf(\"],\\\"temp\\\":[\");")
    for i, (rt, tk, tf, sc) in enumerate(temp_cases):
        sep = "," if i else ""
        c_lines.append(
            f"    printf(\"{sep}%.17g\", xeno_df_regime_draft_temp({_c_dbl(rt)}, {tk}u, {_c_dbl(tf)}, {_c_dbl(sc)}));"
        )
    c_lines.append("    printf(\"],\\\"pred\\\":[\");")
    for i, (mid, ci, sj, qe, qb, tm, tk, tp) in enumerate(predict_cases):
        sep = "," if i else ""
        mptr = "NULL" if margin_curves[ci] is None else f"marg_{ci}"
        ns = len(conf_curves[ci])
        c_lines.append(
            f"    printf(\"{sep}%.17g\", xeno_df_survival_predict("
            f"models[{mid}], {sj}u, conf_{ci}, {mptr}, {ns}u, "
            f"{_c_dbl(qe)}, {_c_dbl(qb)}, {_c_dbl(tm)}, {tk}u, {_c_dbl(tp)}));"
        )
    c_lines.append("    printf(\"],\\\"depth\\\":[\");")
    for i, (mid, ci, qe, qb, tm, tk, tp, bc, sc) in enumerate(depth_cases):
        sep = "," if i else ""
        mptr = "NULL" if margin_curves[ci] is None else f"marg_{ci}"
        ns = len(conf_curves[ci])
        c_lines.append(
            f"    {{ double et = 0.0; uint32_t dk = xeno_df_survival_choose_depth("
            f"models[{mid}], conf_{ci}, {mptr}, {ns}u, "
            f"{_c_dbl(qe)}, {_c_dbl(qb)}, {_c_dbl(tm)}, {tk}u, {_c_dbl(tp)}, "
            f"{_c_dbl(bc)}, {_c_dbl(sc)}, &et); "
            f"printf(\"{sep}[%u,%.17g]\", dk, et); }}"
        )
    c_lines += ["    printf(\"]}\\n\");", "    return 0;", "}"]

    tmp_dir = Path(tempfile.mkdtemp(prefix="xeno_stop_parity_"))
    try:
        src = tmp_dir / "parity.c"
        exe = tmp_dir / "parity.exe"
        src.write_text("\n".join(c_lines) + "\n", encoding="utf-8")
        subprocess.run(
            [
                gcc,
                "-std=c99",
                "-O2",
                "-Wall",
                "-Wextra",
                "-Werror",
                "-ffp-contract=off",
                "-DNDEBUG",
                f"-I{REPO / 'core'}",
                str(src),
                "-o",
                str(exe),
                "-lm",
            ],
            check=True,
            capture_output=True,
            text=True,
        )
        proc = subprocess.run([str(exe)], check=True, capture_output=True, text=True)
        got_c = json.loads(proc.stdout)
    finally:
        shutil.rmtree(tmp_dir, ignore_errors=True)

    py_models = [model, ext_model, SurvivalStopModel.default(), None]
    max_diff = 0.0

    for i, args in enumerate(q_age_cases):
        pv = q_age_relax(*args)
        diff = abs(pv - got_c["q_age"][i])
        max_diff = max(max_diff, diff)
        assert diff < 1e-12, f"q_age[{i}] diff={diff}: py={pv} c={got_c['q_age'][i]}"

    for i, args in enumerate(temp_cases):
        pv = regime_draft_temp(*args)
        diff = abs(pv - got_c["temp"][i])
        max_diff = max(max_diff, diff)
        assert diff < 1e-12, f"temp[{i}] diff={diff}: py={pv} c={got_c['temp'][i]}"

    for i, (mid, ci, sj, qe, qb, tm, tk, tp) in enumerate(predict_cases):
        pv = survival_predict(
            py_models[mid], sj, conf_curves[ci], margin_curves[ci], len(conf_curves[ci]), qe, qb, tm, tk, tp
        )
        diff = abs(pv - got_c["pred"][i])
        max_diff = max(max_diff, diff)
        assert diff < 1e-12, f"pred[{i}] diff={diff}: py={pv} c={got_c['pred'][i]}"

    for i, (mid, ci, qe, qb, tm, tk, tp, bc, sc) in enumerate(depth_cases):
        pk, pe = survival_choose_depth(
            py_models[mid], conf_curves[ci], margin_curves[ci], len(conf_curves[ci]), qe, qb, tm, tk, tp, bc, sc
        )
        ck, ce = got_c["depth"][i]
        assert pk == ck, f"depth[{i}] k mismatch: py={pk} c={ck}"
        diff = abs(pe - ce)
        max_diff = max(max_diff, diff)
        assert diff < 1e-12, f"depth[{i}] e_tok diff={diff}: py={pe} c={ce}"

    print(f"survival_c99_parity: max_abs_diff={max_diff:.3e}")


def test_json_shadow_suffix_drafter_falsification():
    from xeno_py.dflash_tree import JsonShadowSuffixDrafter, SuffixAutomatonDrafter

    source = 'def solve(x):\n    return "ok"\n    # end\tnow\\done'
    escaped_query = 'def solve(x):\\n    return \\"'
    expected_tail = 'ok\\"\\n    # end\\tnow\\\\done'

    # 1. Prove raw SuffixAutomatonDrafter fails to match escaped suffix & misses ok\".
    raw_only = SuffixAutomatonDrafter(max_branches=3, max_depth=8)
    raw_only.extend_many(source.encode("utf-8"))
    raw_mlen, _ = raw_only.longest_suffix_match(escaped_query.encode("utf-8"))
    assert raw_mlen < len(escaped_query), f"raw unexpectedly matched full escaped query: {raw_mlen}"

    raw_cur = escaped_query.encode("utf-8")
    raw_recovered = bytearray()
    for _ in range(4):
        sc = raw_only.continuation_scores(raw_cur, max_len=32)
        if not sc:
            break
        nxt = max(sc.items(), key=lambda kv: (kv[1], -kv[0]))[0]
        raw_recovered.append(nxt)
        raw_cur = raw_cur + bytes([nxt])
    assert raw_recovered.decode("utf-8", errors="replace") != 'ok\\"'

    # 2. JsonShadowSuffixDrafter stays lazy on raw queries, flips True on escaped query,
    #    and recovers 100% of the escaped continuation.
    drafter = JsonShadowSuffixDrafter(max_branches=3, max_depth=8)
    drafter.extend_text(source)
    assert drafter.has_shadow_built is False

    # Raw match in auto mode must NOT build shadow SAM.
    raw_scores = drafter.continuation_scores('def solve(x):\n    return "', json_mode="auto")
    assert drafter.has_shadow_built is False
    assert max(raw_scores.items(), key=lambda kv: kv[1])[0] == ord("o")

    # Explicit json_mode=False must NOT build shadow SAM.
    _ = drafter.continuation_scores(escaped_query, json_mode=False)
    assert drafter.has_shadow_built is False

    # Auto mode on JSON-escaped suffix lazily builds shadow SAM and recovers 100% of continuation.
    cur = escaped_query
    recovered_chars = []
    for step in range(len(expected_tail)):
        sc = drafter.continuation_scores(cur, json_mode="auto", max_len=32)
        if step == 0:
            assert drafter.has_shadow_built is True
        assert sc, f"shadow returned empty scores at step {step}"
        nxt = max(sc.items(), key=lambda kv: (kv[1], -kv[0]))[0]
        ch = chr(nxt)
        recovered_chars.append(ch)
        cur += ch
    recovered = "".join(recovered_chars)
    assert recovered == expected_tail
    assert recovered.startswith('ok\\"')

    # 3. draft_tree() returns a valid connected DraftTree recovering escaped continuation.
    tree = drafter.draft_tree(escaped_query, k=16, json_mode="auto", max_depth=4)
    _assert_tree_invariants(tree)
    assert len(tree) == 5  # root + 'o', 'k', '\\', '"'
    assert bytes(tree.token_ids[1:].tolist()).decode("utf-8") == 'ok\\"'

    # 4. extend_text invalidates shadow lazily; json_mode=True forces rebuild.
    drafter.extend_text("\n# more\ttext")
    assert drafter.has_shadow_built is False
    sc_forced = drafter.continuation_scores("more\\t", json_mode=True)
    assert drafter.has_shadow_built is True
    assert max(sc_forced.items(), key=lambda kv: kv[1])[0] == ord("t")

    # 5. extend_tokens invalidates shadow and handles split multi-byte UTF-8.
    drafter.extend_tokens("🔥".encode("utf-8")[:2])
    assert drafter.has_shadow_built is False
    drafter.extend_tokens("🔥".encode("utf-8")[2:])
    assert drafter.has_shadow_built is False
    t_tree = drafter.draft_tree("more\\ttext", k=8, json_mode=True, max_depth=4)
    _assert_tree_invariants(t_tree)

    # 6. Custom encode_fn/decode_fn and error guard when decode_fn omitted for token segments.
    def enc_fn(s: str):
        return [ord(ch) + 10 for ch in s]

    def dec_fn(toks):
        return "".join(chr(int(t) - 10) for t in toks)

    custom = JsonShadowSuffixDrafter(encode_fn=enc_fn, decode_fn=dec_fn)
    custom.extend_text('a\n"b"')
    assert custom.has_shadow_built is False
    c_sc = custom.continuation_scores('a\\n\\"', json_mode="auto")
    assert custom.has_shadow_built is True
    assert max(c_sc.items(), key=lambda kv: kv[1])[0] == ord("b") + 10

    no_dec = JsonShadowSuffixDrafter(encode_fn=enc_fn)
    no_dec.extend_tokens([107, 108])
    with pytest.raises(ValueError, match="decode_fn"):
        no_dec.continuation_scores("a", json_mode=True)

    with pytest.raises(ValueError, match="json_mode"):
        drafter.continuation_scores("a", json_mode="invalid")

    print(
        f"json_shadow_falsification: raw_mlen={raw_mlen}/{len(escaped_query)} "
        f"raw_rec={raw_recovered.decode('utf-8', errors='replace')!r} "
        f"shadow_rec={recovered!r}"
    )


def test_dice_gumbel_and_verify_exact_ar_parity():
    from xeno_py.dflash_tree import (
        build_dice_tree,
        dice_gumbel_draws,
        dice_hash64,
        dice_score_candidates,
        dice_u01,
        verify_tree_dice_gumbel,
    )

    # Exact bit-level determinism & open-interval bounds.
    h1 = dice_hash64(123456789, 1, 7, 42)
    h2 = dice_hash64(123456789, 1, 7, 42)
    assert h1 == h2
    assert h1 != dice_hash64(123456789, 1, 7, 43)
    for pos in (0, 1, 17, 1024):
        for tid in (0, 1, 15, 255):
            u = dice_u01(99, 1, pos, tid)
            assert 0.0 < u < 1.0

    # Candidate probabilities sum to 1 and remain strictly positive.
    probs = dice_score_candidates([2.0, 0.5, -1.0, 1.2], [4, 7, 11, 2], seed=77, abs_pos=3)
    assert probs.shape == (4,)
    assert np.all(probs > 0.0)
    assert np.isclose(probs.sum(), 1.0, atol=1e-12)

    # Exact root-to-bonus parity vs autoregressive same-draw Gumbel-Max.
    rng = np.random.default_rng(2027)
    vocab = 32
    v_ids = np.arange(vocab, dtype=np.int64)
    for trial in range(25):
        seed = 1000 + trial
        base_pos = 5 + trial
        cand_ids = [int(rng.integers(0, vocab))]
        cand_logits = [0.0]
        parents = [-1]
        for i in range(1, 10):
            cand_ids.append(int(rng.integers(0, vocab)))
            cand_logits.append(float(rng.normal(0.0, 1.5)))
            parents.append(int(rng.integers(0, i)))
        tree = build_dice_tree(cand_ids, cand_logits, parents, k=8, seed=seed, base_pos=base_pos)
        _assert_tree_invariants(tree)
        target_logits = rng.normal(0.0, 2.0, size=(len(tree), vocab))

        for temp in (0.0, 0.8, 1.0):
            emitted, path = verify_tree_dice_gumbel(tree, target_logits, seed, base_pos, temp=temp)
            assert len(emitted) == len(path)
            assert path[0] == 0
            # Independent autoregressive oracle
            depths = tree.depths()
            children = tree.children_map()
            cur = 0
            oracle_emitted = []
            oracle_path = [0]
            while True:
                scores = target_logits[cur] / temp + dice_gumbel_draws(seed, base_pos + int(depths[cur]), v_ids) if temp > 0.0 else target_logits[cur]
                want = int(np.argmax(scores))
                oracle_emitted.append(want)
                matches = [c for c in children[cur] if int(tree.token_ids[c]) == want]
                if not matches:
                    break
                cur = max(matches, key=lambda c: float(tree.draft_probs[c]))
                oracle_path.append(cur)
            assert emitted == oracle_emitted
            assert path == oracle_path

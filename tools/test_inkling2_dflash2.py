"""Tests of inkling2_dflash2.py (the DFlash2 drafter oracle) and inkling2_dflash2_run.py (its policy simulation), with
tiny shapes and no weights. Run, from tools/, in a venv that has torch:

  <reference venv>/bin/python -m unittest test_inkling2_dflash2

Without torch the oracle tests skip; the simulation tests need no torch."""
import math
import unittest

import inkling2_dflash2_run as run

try:
    import torch

    import inkling2_dflash2 as d
except ImportError:
    torch = d = None

needs_torch = unittest.skipIf(torch is None, "the package torch is absent")


def tiny_config(**over):
    """A config of the drafter's shape family with tiny sizes."""
    base = dict(hidden=16, heads=4, kv_heads=2, head_dim=4, layers=2, intermediate=24, eps=1e-6, theta=10000.0,
                window=10, block=8, conv_taps=2, conv_group=4, softcap=30.0, softcap_after=True, mask_token=3,
                rank=4, top_k=3, n_taps=4, vocab=40)
    base.update(over)
    return d.Config(**base)


def tiny_drafter(cfg, padded=48, seed=0):
    """A drafter with seeded random weights of the names and shapes of the real checkpoint."""
    g = torch.Generator().manual_seed(seed)
    r = lambda *s: torch.randn(*s, generator=g) * 0.3
    H, D, G = cfg.hidden, cfg.head_dim, cfg.hidden // cfg.conv_group
    w = {"fc.weight": r(H, cfg.n_taps * H), "hidden_norm.weight": 1 + r(H), "norm.weight": 1 + r(H),
         "candidate_selector.hidden_projection.weight": r(cfg.rank, H),
         "candidate_selector.predecessor_codebook": r(padded, cfg.rank),
         "candidate_selector.successor_codebook": r(padded, cfg.rank)}
    for i in range(cfg.layers):
        p = f"layers.{i}."
        w.update({p + "input_layernorm.weight": 1 + r(H), p + "post_attention_layernorm.weight": 1 + r(H),
                  p + "self_attn.q_proj.weight": r(cfg.heads * D, H), p + "self_attn.k_proj.weight": r(cfg.kv_heads * D, H),
                  p + "self_attn.v_proj.weight": r(cfg.kv_heads * D, H), p + "self_attn.o_proj.weight": r(H, cfg.heads * D),
                  p + "self_attn.q_norm.weight": 1 + r(D), p + "self_attn.k_norm.weight": 1 + r(D),
                  p + "mlp.gate_proj.weight": r(cfg.intermediate, H), p + "mlp.up_proj.weight": r(cfg.intermediate, H),
                  p + "mlp.down_proj.weight": r(H, cfg.intermediate)})
        for conv in ("attention_conv", "mlp_conv"):
            w[p + conv + ".base_kernel"] = r(2, cfg.conv_taps, H)
            w[p + conv + ".kernel_projection.weight"] = r(2 * cfg.conv_taps * G, H)
    embed, embed_norm, unembed = r(padded, H), 1 + r(H), r(padded, H)
    return d.Drafter(cfg, w, embed, embed_norm, unembed)


@needs_torch
class PartsTest(unittest.TestCase):
    def test_rms_uses_a_plain_weight_in_f32(self):
        out = d.rms(torch.tensor([[3.0, 4.0]]), torch.tensor([1.0, 2.0]), eps=0.0)
        s = math.sqrt(12.5)
        self.assertEqual(out.dtype, torch.float32)
        self.assertTrue(torch.allclose(out, torch.tensor([[3 / s, 8 / s]])))

    def test_rope_rotates_halves(self):
        y = d.rope(torch.tensor([[[1.0, 0.0, 0.0, 0.0]]]), torch.tensor([1]), theta=1.0)
        self.assertTrue(torch.allclose(y[0, 0], torch.tensor([math.cos(1), 0.0, math.sin(1), 0.0])))

    def test_the_conv_reads_the_row_before_inside_a_block_only(self):
        # 2 groups of 2 channels, block 2: rows 0 and 2 start a block, so only rows 1 and 3 read their row before.
        x = torch.tensor([[1.0, 1.0, 1.0, 1.0], [2.0, 2.0, 2.0, 2.0], [3.0, 3.0, 3.0, 3.0], [4.0, 4.0, 4.0, 4.0]])
        base = torch.tensor([[1.0, 1.0, 1.0, 1.0], [10.0, 10.0, 10.0, 10.0]])  # [taps, H]
        delta = torch.zeros(4, 2, 2)  # [rows, taps, groups]
        delta[1, 1, 1] = 1.0  # row 1, tap 1, group 1: coefficient 11 on the channels 2 and 3
        out = d.grouped_conv(x, delta, base, block=2, group=2)
        self.assertTrue(torch.equal(out[0], x[0]))
        self.assertTrue(torch.equal(out[1], torch.tensor([2 + 10.0, 2 + 10.0, 2 + 11.0, 2 + 11.0])))
        self.assertTrue(torch.equal(out[2], x[2]))  # not 3 + 10 * 2: row 2 starts a block
        self.assertTrue(torch.equal(out[3], torch.tensor([4 + 30.0] * 4)))

    def test_the_block_mask_is_bidirectional_and_the_window_bounds_each_row(self):
        # Block at positions 10..17, window 10: row i (position 10 + i) reads keys at positions >= 10 + i - 9.
        m = d.window_mask(first_pos=10, lo=0, block=8, window=10)
        self.assertEqual(tuple(m.shape), (8, 18))
        self.assertTrue(m[:, 10:].all())  # every row reads every row of the block, later ones too
        for i in range(8):
            self.assertEqual(int(m[i, :10].sum()), 9 - i)
            self.assertTrue(bool(m[i, i + 1]))
            self.assertFalse(bool(m[i, i]))
        self.assertEqual(d.window_start(10, 10), 1)
        self.assertEqual(d.window_start(3, 10), 0)

    def test_the_top_candidates_ignore_the_padded_rows(self):
        logits = torch.zeros(1, 10)
        logits[0, 2], logits[0, 5], logits[0, 8] = 1.0, 2.0, 9.0  # 8 is a padded row of an unpadded vocab of 6
        vals, ids = d.top_candidates(logits, vocab=6, k=2)
        self.assertEqual(ids.tolist(), [[5, 2]])
        self.assertTrue(torch.equal(vals, torch.tensor([[2.0, 1.0]])))

    def test_edge_scores_read_the_anchor_then_the_candidates_before(self):
        pred = torch.zeros(6, 2)
        succ = torch.zeros(6, 2)
        pred[0], pred[4], pred[1] = torch.tensor([1.0, 0.0]), torch.tensor([0.0, 1.0]), torch.tensor([2.0, 2.0])
        succ[1], succ[2], succ[3] = torch.tensor([1.0, 0.0]), torch.tensor([0.0, 1.0]), torch.tensor([1.0, 1.0])
        cand = torch.tensor([[1, 2], [3, 1]])  # 2 steps, top 2
        unary = torch.tensor([[0.5, 0.0], [0.0, 0.25]])
        hidden = torch.tensor([[1.0, 1.0], [1.0, 3.0]])
        s = d.edge_scores(pred, succ, cand, unary, hidden, anchor=4)
        # step 0, every predecessor slot is the anchor (row 4 = [0, 1]): candidate 1 -> 0, candidate 2 -> 1.
        self.assertTrue(torch.equal(s[0], torch.tensor([[0.5, 1.0], [0.5, 1.0]])))
        # step 1, predecessor slot 0 is candidate 1 of step 0 ([2, 2] * h [1, 3] = [2, 6]); slot 1 is token 2 ([0, 0]).
        self.assertTrue(torch.equal(s[1], torch.tensor([[8.0, 2.25], [0.0, 0.25]])))

    def test_the_walk_follows_the_chosen_slot_and_gives_its_softmax_probability(self):
        scores = torch.tensor([[[0.0, 1.0], [5.0, 0.0]], [[2.0, 0.0], [0.0, 3.0]]])
        cand = torch.tensor([[7, 9], [4, 6]])
        tokens, conf = d.walk(scores, cand)
        # step 0 reads slot 0 (the anchor's row): picks index 1 (token 9); step 1 reads row 1: picks index 1 (token 6).
        self.assertEqual(tokens, [9, 6])
        self.assertAlmostEqual(conf[0], 1 / (1 + math.exp(-1)), places=6)
        self.assertAlmostEqual(conf[1], 1 / (1 + math.exp(-3)), places=6)

    def test_the_softcap_mode_follows_the_config(self):
        u, e = torch.tensor([20.0]), torch.tensor([20.0])
        self.assertAlmostEqual(float(d.cap_scores(u, e, 30.0, after=True)), 30 * math.tanh(40 / 30), places=4)
        self.assertAlmostEqual(float(d.cap_scores(u, e, 30.0, after=False)), 30 * math.tanh(20 / 30) + 20, places=4)

    def test_the_config_refuses_what_the_oracle_does_not_model(self):
        good = {"hidden_size": 16, "num_attention_heads": 4, "num_key_value_heads": 2, "head_dim": 4,
                "num_hidden_layers": 2, "intermediate_size": 24, "rms_norm_eps": 1e-6, "sliding_window": 10,
                "rope_parameters": {"rope_type": "default", "rope_theta": 10000.0}, "is_causal": False,
                "layer_types": ["sliding_attention"] * 2, "hidden_act": "silu",
                "dflash_config": {"block_size": 8, "conv_kernel_size": 2, "conv_group_size": 4,
                                  "final_logit_softcapping": 30.0, "mask_token_id": 3, "selector_rank": 4,
                                  "selector_top_k": 3, "selector_softcap_mode": "after_correction",
                                  "target_layer_ids": [5, 23, 41, 48]}}
        self.assertEqual(d.Config.from_json(good, vocab=40), tiny_config())
        import copy
        for path, value in [(("is_causal",), True), (("layer_types",), ["full_attention"] * 2),
                            (("dflash_config", "selector_softcap_mode"), "sideways"),
                            (("rope_parameters", "rope_type"), "yarn")]:
            bad = copy.deepcopy(good)
            node = bad
            for k in path[:-1]:
                node = node[k]
            node[path[-1]] = value
            with self.assertRaises(ValueError):
                d.Config.from_json(bad, vocab=40)


@needs_torch
class DrafterTest(unittest.TestCase):
    def setUp(self):
        self.cfg = tiny_config()
        self.dr = tiny_drafter(self.cfg)
        g = torch.Generator().manual_seed(1)
        self.feats = torch.randn(20, 4, self.cfg.hidden, generator=g)
        self.kv = self.dr.context_kv(self.feats)

    def test_a_block_gives_7_drafts_and_7_confidences_in_the_unpadded_vocab(self):
        tokens, conf = self.dr.block(5, 12, self.kv)
        self.assertEqual(len(tokens), 7)
        self.assertEqual(len(conf), 7)
        self.assertTrue(all(0 <= t < self.cfg.vocab for t in tokens))
        self.assertTrue(all(1 / self.cfg.top_k - 1e-6 <= c <= 1.0 for c in conf))
        self.assertEqual((tokens, conf), self.dr.block(5, 12, self.kv))  # same inputs, same drafts

    def test_the_padded_rows_never_win_even_with_the_largest_logits(self):
        dr = tiny_drafter(self.cfg)
        kv = dr.context_kv(self.feats)
        h = dr.block(5, 12, kv, hidden_out=True)
        # Padded row vocab + j gets 1000 times mask row j + 1: the largest logit of that row by far.
        dr.unembed[self.cfg.vocab:self.cfg.vocab + 7] = 1e3 * h[1:]
        tokens, _ = dr.block(5, 12, kv)
        self.assertTrue(all(t < self.cfg.vocab for t in tokens))

    def test_context_outside_the_window_does_not_move_the_draft_and_inside_does(self):
        # Block at 12, window 10: the widest row (row 0) reads positions >= 3.
        out = self.dr.block(5, 12, self.kv, hidden_out=True)
        far = self.feats.clone()
        far[:3] = torch.randn(3, 4, self.cfg.hidden)
        far[12:] = torch.randn(8, 4, self.cfg.hidden)  # positions at and after the block are not context
        self.assertTrue(torch.equal(self.dr.block(5, 12, self.dr.context_kv(far), hidden_out=True), out))
        near = self.feats.clone()
        near[3] += 1.0
        self.assertFalse(torch.equal(self.dr.block(5, 12, self.dr.context_kv(near), hidden_out=True), out))

    def test_the_last_row_reaches_the_first_bidirectionally(self):
        # Row 7's hidden moves when the anchor token changes: the block is not causal.
        a = self.dr.block(5, 12, self.kv, hidden_out=True)
        b = self.dr.block(6, 12, self.kv, hidden_out=True)
        self.assertFalse(torch.equal(a[7], b[7]))

    def test_the_second_half_of_each_conv_acts_on_the_sublayer_output(self):
        # Side 1 of a conv as the identity (tap 0 = 1, tap 1 = 0, no projection) against side 1 as a factor of 2: the
        # hidden rows must differ, for the attention conv and for the MLP conv.
        G = self.cfg.hidden // self.cfg.conv_group
        rows = 2 * self.cfg.conv_taps * G
        for conv in ("attention_conv", "mlp_conv"):
            outs = []
            for scale in (1.0, 2.0):
                dr = tiny_drafter(self.cfg)
                L = dr.layers[0]
                L[conv + ".base"][1] = 0.0
                L[conv + ".base"][1, 0] = scale
                L[conv + ".proj"][rows // 2:] = 0.0  # the side-1 coefficients of the projection
                outs.append(dr.block(5, 12, dr.context_kv(self.feats), hidden_out=True))
            self.assertFalse(torch.allclose(outs[0], outs[1]), conv)

    def test_ring_bf16_rounds_the_context_keys_and_values_as_the_engine_ring_does(self):
        rounded = self.dr.context_kv(self.feats, ring_bf16=True)
        for (k, v), (rk, rv) in zip(self.kv, rounded):
            self.assertTrue(torch.equal(rk, k.to(torch.bfloat16).float()))
            self.assertTrue(torch.equal(rv, v.to(torch.bfloat16).float()))
        self.assertFalse(all(torch.equal(k, rk) for (k, _), (rk, _) in zip(self.kv, rounded)))

    def test_the_trace_holds_the_residual_after_the_embedding_and_each_half_layer(self):
        tokens, conf, trace = self.dr.block(5, 12, self.kv, trace=True)
        self.assertEqual((tokens, conf), self.dr.block(5, 12, self.kv))
        self.assertEqual(len(trace), 1 + 2 * self.cfg.layers)
        self.assertTrue(torch.equal(trace[0], self.dr.embed_rows([5] + [self.cfg.mask_token] * 7)))
        # The final hidden rows are the norm of the last residual.
        h = self.dr.block(5, 12, self.kv, hidden_out=True)
        self.assertTrue(torch.equal(h, d.rms(trace[-1], self.dr.norm, self.cfg.eps)))

    def test_vectorized_attention_equals_a_loop_over_query_rows(self):
        g = torch.Generator().manual_seed(2)
        q, k, v = torch.randn(8, 4, 4, generator=g), torch.randn(14, 2, 4, generator=g), torch.randn(14, 2, 4, generator=g)
        mask = d.window_mask(first_pos=10, lo=4, block=8, window=10)
        out = d.attention(q, k, v, mask)
        for i in range(8):
            keep = mask[i]
            for h in range(4):
                kv = h // 2
                s = (k[keep, kv] @ q[i, h]) / 2.0
                ref = s.softmax(0) @ v[keep, kv]
                self.assertTrue(torch.allclose(out[i, h * 4:(h + 1) * 4], ref, atol=1e-6))


class BlockCheckTest(unittest.TestCase):
    """The comparisons of inkling2_dflash2_block_check.py (the gates of stages c2 and c3)."""

    def test_the_first_draft_agreement_and_the_agreeing_path(self):
        import inkling2_dflash2_block_check as bc

        eng = [[1, 2, 3], [4, 5, 6], [7, 8, 9], [1, 1, 1]]
        ref = [[1, 2, 0], [4, 0, 6], [0, 8, 9], [1, 1, 1]]
        self.assertEqual(bc.first_agreement(eng, ref), 0.75)
        self.assertEqual([bc.agreeing_steps(e, r) for e, r in zip(eng, ref)], [2, 1, 0, 3])

    @needs_torch
    def test_the_row_ratio_is_the_largest_gap_over_the_rms_of_each_row(self):
        import inkling2_dflash2_block_check as bc

        ref = torch.tensor([[3.0, 4.0], [1.0, 1.0]])
        eng = ref + torch.tensor([[0.0, 1e-3], [2e-3, -1e-3]])
        got = bc.row_ratio(eng, ref)
        self.assertAlmostEqual(got[0], 1e-3 / math.sqrt(12.5), places=6)
        self.assertAlmostEqual(got[1], 2e-3, places=6)

    @needs_torch
    def test_a_stage_is_measured_against_the_larger_of_its_input_and_output_rms(self):
        import inkling2_dflash2_block_check as bc

        # A half layer that cancels its input: rms in 4, out 0.5; an error of 1e-3 is 2.5e-4 of the larger scale.
        ref_in = torch.tensor([[4.0, 4.0]])
        ref_out = torch.tensor([[0.5, 0.5]])
        eng = ref_out + torch.tensor([[1e-3, 0.0]])
        self.assertAlmostEqual(bc.stage_ratio(eng, ref_in, ref_out)[0], 2.5e-4, places=7)
        self.assertAlmostEqual(bc.stage_ratio(eng, ref_out, ref_out)[0], 2e-3, places=7)

    def test_the_confidence_gate_bounds_the_tail_and_counts_the_outliers(self):
        import inkling2_dflash2_block_check as bc

        fine = [1e-6] * 9998 + [5e-5, 8e-3]
        self.assertEqual(bc.confidence_problems(fine), [])
        too_many = [1e-6] * 9900 + [2e-3] * 100
        self.assertTrue(any("1e-03" in p for p in bc.confidence_problems(too_many)))
        wide_tail = [1e-6] * 9900 + [5e-4] * 100
        self.assertTrue(any("99.9" in p for p in bc.confidence_problems(wide_tail)))

    def test_the_ring_digest_reads_the_keys_then_the_values(self):
        import inkling2_dflash2_block_check as bc

        self.assertNotEqual(bc.ring_digest(b"ab", b"c"), bc.ring_digest(b"a", b"bc"[::-1]))
        self.assertEqual(bc.ring_digest(b"ab", b"c"), bc.ring_digest(b"ab", b"c"))


class ChainTest(unittest.TestCase):
    """The simulation over drafts known at every anchor position (no torch)."""

    def setUp(self):
        # ids 0..11, start 2. Drafts at anchor a predict a+1, a+2, ...: right for 2 tokens at even anchors, 0 at odd.
        self.ids = list(range(100, 112))
        self.rows = {}
        for a in range(2, 11):
            good = 2 if a % 2 == 0 else 0
            drafts = [self.ids[a + 1 + j] if j < good and a + 1 + j < 12 else -1 for j in range(7)]
            self.rows[a] = (drafts, [0.9 if j < good else 0.1 for j in range(7)])
        self.text = {"ids": self.ids, "start": 2, "rows": self.rows, "kind": "chat", "name": "t"}

    def test_accepted_stops_at_the_end_of_the_text(self):
        self.assertEqual(run.accepted([5, 6, 7], [5, 6]), 2)

    def test_fixed_k_chain(self):
        blocks = run.chain(self.text, run.Fixed(7))
        # anchor 2: 2 right -> 3 tokens, next anchor 5 (odd): 0 -> 6 (even): 2 -> 9: 0 -> 10. A block drafts at most the
        # tokens of text left after its anchor (6 at anchor 5, 1 at anchor 10).
        self.assertEqual([(b.anchor, b.drafted, b.accepted) for b in blocks],
                         [(2, 7, 2), (5, 6, 0), (6, 5, 2), (9, 2, 0), (10, 1, 1)])
        self.assertEqual(sum(b.tokens for b in blocks), 10)  # k + 1 a block, as in M1

    def test_cost_and_speed(self):
        pts = [(1, 1.0), (8, 1.8)]
        blocks = run.chain(self.text, run.Fixed(1))
        tokens = sum(b.tokens for b in blocks)
        spent = sum(run.cost(b.drafted + 1, pts) + (0.3 if b.head else 0.0) for b in blocks)
        self.assertAlmostEqual(run.speed(blocks, pts, head=0.3, skip=0.0), tokens / spent)
        self.assertTrue(all(b.head for b in blocks))

    def test_confidence_truncation_keeps_the_prefix_worth_its_rows(self):
        cal = run.Calibration(depths=7, edges=[0.0, 0.5, 1.0])
        for a, (dr, cf) in self.rows.items():
            cal.add(dr, cf, self.ids[a + 1:a + 8])
        pts = [(1, 1.0), (2, 1.2), (3, 1.4), (8, 2.4)]
        pol = run.Truncate(cal, pts, rate=1.0)
        self.assertEqual(pol.keep([0.9, 0.9, 0.1, 0.1, 0.1, 0.1, 0.1]), 2)
        self.assertEqual(pol.keep([0.1] * 7), 0)

    def test_calibration_counts_a_depth_only_after_the_drafts_before_it_are_right(self):
        cal = run.Calibration(depths=3, edges=[0.0, 1.0])
        cal.add([1, 2, 3], [0.5, 0.5, 0.5], [9, 2, 3])  # depth 1 wrong: depths 2 and 3 are not reached
        cal.add([1, 2, 3], [0.5, 0.5, 0.5], [1, 2, 9])
        self.assertEqual([cal.n[d][0] for d in range(3)], [2, 1, 1])
        self.assertEqual([cal.hits[d][0] for d in range(3)], [1, 1, 0])

    def test_backoff_skips_the_drafter_after_a_refusal(self):
        blocks = run.chain(self.text, run.Fixed(7), backoff=2)
        # anchor 2 (2 right) -> 5 refused -> plain 6, 7 -> anchor 8 (2 right) -> 11 is the last token.
        self.assertEqual([(b.anchor, b.drafted, b.head) for b in blocks],
                         [(2, 7, True), (5, 6, True), (6, 0, False), (7, 0, False), (8, 3, True)])
        pts = [(1, 1.0), (8, 1.8)]
        with_skip = run.speed(blocks, pts, head=0.3, skip=0.05)
        without = run.speed(blocks, pts, head=0.3, skip=0.0)
        self.assertLess(with_skip, without)

    def test_lookup_first_uses_the_lookup_draft_and_no_head(self):
        ids = [1, 2, 3, 1, 2, 3, 1, 2, 3, 1]
        text = {"ids": ids, "start": 3, "kind": "code", "name": "l",
                "rows": {a: ([-1] * 7, [0.5] * 7) for a in range(3, 9)}}
        blocks = run.chain(text, run.Fixed(7), lookup_cfg=(7, 1))
        self.assertFalse(blocks[0].head)
        self.assertGreater(blocks[0].accepted, 0)

    def test_truncate_chain_returns_the_blocks_of_its_final_rate(self):
        texts = [dict(self.text, name=n) for n in ("a", "b")]
        # A third row so dear that the rate decides: at rate 1.0 the second draft is kept, at the run's rate not.
        pts = [(1, 1.0), (2, 1.2), (3, 1.92), (8, 4.0)]
        blocks, rate = run.truncate_chain(texts, pts, head=0.3, skip=0.05, rounds=1)
        cal = run.calibrate(texts, skip_name="a")
        self.assertEqual(blocks["a"], run.chain(texts[0], run.Truncate(cal, pts, rate)))
        self.assertNotEqual(blocks["a"], run.chain(texts[0], run.Truncate(cal, pts, 1.0)))

    def test_break_even_head_cost_gives_speed_one(self):
        pts = [(1, 1.0), (8, 1.8)]
        blocks = run.chain(self.text, run.Fixed(2))
        h = run.break_even(blocks, pts, skip=0.0, target=1.0)
        self.assertAlmostEqual(run.speed(blocks, pts, head=h, skip=0.0), 1.0, places=9)


if __name__ == "__main__":
    unittest.main()

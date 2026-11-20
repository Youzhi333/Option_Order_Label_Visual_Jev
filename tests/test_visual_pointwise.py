"""Pure math of the pointwise visual readout and its offline priors."""
from __future__ import annotations

import importlib.util
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
_spec = importlib.util.spec_from_file_location(
    "eval_visual_pointwise", ROOT / "scripts" / "eval_visual_pointwise.py")
vp = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(vp)


def test_pointwise_softmax_matches_hand_value():
    assert np.allclose(vp.pointwise_probs([0.0, 0.0]), [0.5, 0.5])
    assert np.allclose(vp.pointwise_probs([0.0, np.log(3.0)]), [0.25, 0.75])


def test_pointwise_is_listing_order_invariant_up_to_index():
    f = np.array([0.3, -0.2, 1.1])
    assert np.allclose(vp.pointwise_probs(f[::-1])[::-1], vp.pointwise_probs(f))


def test_option_prompt_sees_no_other_option():
    text = vp.build_pointwise_user("STATE", "Which one?", "the red one")
    assert "the red one" in text and "Which one?" in text
    assert "Is this option the correct answer? Answer yes or no." in text
    assert text.count("Option:") == 1


def test_apply_prob_prior_divides_and_renormalises():
    pi = np.array([0.5, 0.3, 0.2])
    q = np.array([0.5, 0.5, 0.5])          # no-op prior
    assert np.allclose(vp.apply_prob_prior(pi, q, 1.0), pi)
    q = np.array([0.25, 0.5, 1.0])         # boosts the first option
    got = vp.apply_prob_prior(pi, q, 1.0)
    z = pi / q
    assert np.allclose(got, z / z.sum())


def test_batch_prior_turns_on_at_min_n_and_pooled_uses_repeated_labels():
    pis = [np.array([0.5, 0.5]), np.array([0.6, 0.4])]
    keys = ["same", "same"]
    opts = [["a", "b"], ["a", "b"]]
    batch, active, pooled, prior = vp.run_priors(pis, keys, opts, strength=1.0, min_n=2)
    assert active == [False, True]
    assert np.allclose(batch[0], pis[0])
    qhat = np.array([0.55, 0.45])
    assert np.allclose(batch[1], pis[1] / qhat / (pis[1] / qhat).sum())
    assert np.allclose(prior["a"], 0.55) and np.allclose(prior["b"], 0.45)
    # the pooled prior also applies to the first item, because a and b each occur twice
    assert np.allclose(pooled[0], [0.45, 0.55])


def test_pooled_prior_leaves_labels_below_min_n_unchanged():
    pis = [np.array([0.7, 0.3])]
    _, _, pooled, prior = vp.run_priors(pis, ["k"], [["only", "once"]],
                                        strength=1.0, min_n=2)
    assert prior == {}
    assert np.allclose(pooled[0], pis[0])


def test_content_free_correction_at_alpha_zero_is_the_real_readout():
    f_real = np.array([0.3, -0.2, 1.1])
    f_grey = np.array([1.0, 0.0, -0.5])
    assert np.allclose(vp.pointwise_probs(f_real - 0.0 * f_grey),
                       vp.pointwise_probs(f_real))
    assert not np.allclose(vp.pointwise_probs(f_real - 0.75 * f_grey),
                           vp.pointwise_probs(f_real))

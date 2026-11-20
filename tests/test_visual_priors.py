"""Offline L0 priors: analytic checks on synthetic per-shift distributions."""
from __future__ import annotations

import importlib.util
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
_spec = importlib.util.spec_from_file_location(
    "eval_visual_priors", ROOT / "scripts" / "eval_visual_priors.py")
vp = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(vp)

from anyjev import Decision, Question  # noqa: E402
from anyjev.calibrate.permute import cyclic_shifts, marginalize  # noqa: E402

PERMS = cyclic_shifts(3)
# deliberately not cyclic-consistent, so the log-mean is not trivially uniform
ROWS = [np.array([[0.6, 0.3, 0.1], [0.2, 0.5, 0.3], [0.4, 0.1, 0.5]]),
        np.array([[0.5, 0.4, 0.1], [0.3, 0.4, 0.3], [0.2, 0.2, 0.6]])]


def _decisions(rows):
    q = Question.choice("Which?", ["a", "b", "c"], name="answer")
    return [Decision(q, np.asarray([1 / 3] * 3), "L0",
                     {"p_pos_raw": np.asarray(p, dtype=float), "perms": PERMS})
            for p in rows]


def test_below_min_n_leaves_every_item_unchanged():
    got, active, counts = vp.batch_prior(_decisions(ROWS), strength=1.0, min_n=3, level="L0")
    assert active == [False, False] and counts == [1, 2]
    for d, row in zip(got, ROWS):
        assert np.allclose(d.probs, marginalize(row, PERMS, "logmean"))


def test_batch_prior_at_min_n_uses_the_running_mean():
    same = [ROWS[0], ROWS[0]]
    got, active, counts = vp.batch_prior(_decisions(same), strength=1.0, min_n=2, level="L0")
    assert active == [False, True] and counts == [1, 2]
    # the second item's prior is its own p_pos, so dividing gives ones and the
    # marginal is uniform
    assert np.allclose(got[1].probs, [1 / 3] * 3)


def test_pooled_prior_uses_the_mean_over_the_same_k():
    same = [ROWS[0], ROWS[0]]
    got = vp.pooled_prior(_decisions(same), strength=1.0, level="L0")
    assert np.allclose(got[0].probs, [1 / 3] * 3)   # mean == row -> uniform
    assert np.allclose(got[1].probs, [1 / 3] * 3)


def test_pooled_prior_changes_a_different_row_and_stays_normalised():
    got = vp.pooled_prior(_decisions(ROWS), strength=1.0, level="L0")
    base = marginalize(ROWS[1], PERMS, "logmean")
    assert not np.allclose(got[1].probs, base)
    assert np.isclose(got[1].probs.sum(), 1.0)

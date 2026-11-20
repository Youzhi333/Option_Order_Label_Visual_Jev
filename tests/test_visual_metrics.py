"""The probability-level bias metrics used by `scripts/eval_visual_bias.py`."""
from __future__ import annotations

import importlib.util
import math
import types
from pathlib import Path

import numpy as np
import pytest

SCRIPT = Path(__file__).resolve().parents[1] / "scripts" / "eval_visual_bias.py"
_spec = importlib.util.spec_from_file_location("eval_visual_bias", SCRIPT)
ev = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(ev)


def test_tv_distance():
    assert ev.tv_distance([1.0, 0.0], [0.0, 1.0]) == pytest.approx(1.0)
    assert ev.tv_distance([0.5, 0.5], [0.5, 0.5]) == pytest.approx(0.0)
    assert ev.tv_distance([0.8, 0.2], [0.2, 0.8]) == pytest.approx(0.6)


def test_kl_divergence():
    assert ev.kl_divergence([0.5, 0.5], [0.5, 0.5]) == pytest.approx(0.0)
    assert ev.kl_divergence([1.0, 0.0], [0.5, 0.5]) == pytest.approx(math.log(2), abs=1e-9)


def test_log_margin():
    assert ev.log_margin([0.9, 0.1]) == pytest.approx(math.log(9.0))
    assert ev.log_margin([0.5, 0.5]) == pytest.approx(0.0)


def test_align_reversed_maps_positions_back():
    assert list(ev.align_reversed([0.1, 0.2, 0.7])) == pytest.approx([0.7, 0.2, 0.1])


def test_pair_stats_on_a_reversal():
    orig = types.SimpleNamespace(probs=np.array([0.8, 0.2]))
    # reversed choices are [b, a], so the model's [b=0.3, a=0.7] aligns to [a=0.7, b=0.3]
    rev = types.SimpleNamespace(probs=np.array([0.3, 0.7]))
    s = ev.pair_stats(orig, rev, ["a", "b"], "a")
    assert s["tv"] == pytest.approx(0.1)
    assert s["p_correct"] == pytest.approx(0.8)
    assert s["p_correct_reversed"] == pytest.approx(0.7)
    assert s["correct_change"] == pytest.approx(0.1)
    assert s["margin"] == pytest.approx(math.log(4.0))
    assert s["margin_reversed"] == pytest.approx(math.log(0.7 / 0.3))


def test_bootstrap_interval_is_ordered_and_contains_the_mean():
    lo, hi = ev.boot_ci([1, 0, 1, 1, 0, 1, 0, 1], n_boot=300)
    assert 0.0 <= lo <= hi <= 1.0
    assert lo <= np.mean([1, 0, 1, 1, 0, 1, 0, 1]) <= hi

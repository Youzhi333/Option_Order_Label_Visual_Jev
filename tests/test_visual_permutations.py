"""Pure helpers of the random-permutation probe."""
from __future__ import annotations

import importlib.util
import random
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
_spec = importlib.util.spec_from_file_location(
    "eval_visual_permutations", ROOT / "scripts" / "eval_visual_permutations.py")
vp = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(vp)


def test_sample_perms_are_distinct_and_exclude_identity():
    perms = vp.sample_perms(4, 5, random.Random(0))
    assert len(perms) == 5
    assert all(sorted(p) == [0, 1, 2, 3] for p in perms)
    assert all(p != [0, 1, 2, 3] for p in perms)
    assert len({tuple(p) for p in perms}) == 5


def test_sample_perms_respects_small_factorials():
    assert len(vp.sample_perms(2, 5, random.Random(0))) == 1
    assert len(vp.sample_perms(3, 5, random.Random(0))) == 5


def test_combine_helpers_are_normalised_and_identical_safe():
    a = np.array([0.7, 0.2, 0.1])
    b = np.array([0.5, 0.3, 0.2])
    for f in (vp.combine_logmean, vp.combine_mean):
        p = f([a, b])
        assert np.isclose(p.sum(), 1.0)
        assert np.allclose(f([a, a]), a)

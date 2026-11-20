"""Pure helpers of the prompt-format robustness check."""
from __future__ import annotations

import importlib.util
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
_spec = importlib.util.spec_from_file_location(
    "eval_visual_formats", ROOT / "scripts" / "eval_visual_formats.py")
vf = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(vf)


def test_format_option_variants():
    assert vf.format_option("A", "red", "dot") == "A. red"
    assert vf.format_option("A", "red", "paren") == "A) red"
    assert vf.format_option("A", "red", "colon") == "A: red"
    assert vf.format_option("A", "red", "option") == "Option A: red"
    with pytest.raises(ValueError):
        vf.format_option("A", "red", "nope")


def test_build_user_uses_only_the_requested_format():
    item = {"question": "Which?", "state": "", "images": ()}
    dot = vf.build_user(item, ["red", "blue"], ["A", "B"], "dot")
    assert "A. red" in dot and "B. blue" in dot
    assert "A) red" not in dot
    opt = vf.build_user(item, ["red", "blue"], ["A", "B"], "option")
    assert "Option A: red" in opt and "Option B: blue" in opt
    assert "A. red" not in opt

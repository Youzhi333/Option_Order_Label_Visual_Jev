"""Pure helpers of the Stage 2 dataset adapters (no downloads needed)."""
from __future__ import annotations

import importlib.util
import random
from pathlib import Path

import pytest

SCRIPT = Path(__file__).resolve().parents[1] / "scripts" / "visual_datasets.py"
_spec = importlib.util.spec_from_file_location("visual_datasets", SCRIPT)
vd = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(vd)


def test_dedupe_keeps_first_occurrence_and_order():
    assert vd.dedupe_options(["a", "b", "a", "c", "b"]) == ["a", "b", "c"]


def test_canonical_options_is_input_order_invariant():
    options = ["b", "a", "c"]
    assert vd.canonical_options(options) == ["a", "b", "c"]
    assert vd.canonical_options(list(reversed(options))) == vd.canonical_options(options)


def test_answer_text_accepts_index_letter_and_parentheses():
    options = ["red", "green", "blue", "yellow"]
    assert vd.answer_text(options, 2) == "blue"
    assert vd.answer_text(options, "B") == "green"
    assert vd.answer_text(options, "(C)") == "blue"
    assert vd.answer_text(options, "z") is None


def test_expand_options_is_deterministic_unique_and_keeps_the_answer():
    options = ["a", "b", "c", "d"]
    pool = [str(i) for i in range(100)]
    first = vd.expand_options(options, "a", pool, 8, random.Random(7))
    second = vd.expand_options(options, "a", pool, 8, random.Random(7))
    assert first == second
    assert len(first) == 8 and len(set(first)) == 8
    assert "a" in first


def test_expand_options_rejects_bad_requests():
    assert vd.expand_options(["a", "b"], "a", ["c"], 1, random.Random(0)) is None
    assert vd.expand_options(["a", "b"], "a", ["c"], 4, random.Random(0)) is None  # pool too small
    assert vd.expand_options(["a", "b"], "a", [str(i) for i in range(100)], 27,
                             random.Random(0)) is None  # above letter readout
    assert vd.expand_options(["a", "b"], "missing", ["c"], 3, random.Random(0)) is None


def test_unknown_dataset_is_rejected():
    with pytest.raises(ValueError):
        vd.load_items("no-such-dataset", limit=1)


def test_coerce_options_parses_mmmu_string_lists():
    assert vd.coerce_options("['$6', '$7']") == ["$6", "$7"]
    assert vd.coerce_options(["a", "b"]) == ["a", "b"]
    assert vd.coerce_options("plain") == ["plain"]

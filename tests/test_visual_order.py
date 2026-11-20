"""Unit tests for the opt-in image placement and the modality-order metrics.

CPU/numpy only: no model is loaded. The real-engine smoke test stays in
`tests/test_visual.py` and is skipped without `ANYJEV_VLM_ENGINE=1`.
"""
from __future__ import annotations

import types

import numpy as np
import pytest

from anyjev import Decider, Question, VisualState
from anyjev.backends.fake import FakeBackend, FakeTokenizer
from anyjev.backends.hf_vlm import (
    _move_image_block,
    _move_image_block_fraction,
    _move_image_block_text,
)
from anyjev.readout import PromptSpec
from anyjev.state import IMAGE_SPLIT, VISUAL_MARK, VISUAL_MARK_RE
from anyjev.visual_order import (
    align_positions,
    dual_order_fuse,
    flip_between,
    logmean,
    modality_flip,
    modality_instability,
    modality_tv,
    tv_between,
)

IMAGE = "/tmp/x.jpg"


# ---- metrics -------------------------------------------------------------

def test_align_positions_and_modality_metrics():
    listing = [2, 0, 1]
    p_slot = np.array([
        [[0.8, 0.1, 0.1], [0.1, 0.8, 0.1], [0.1, 0.1, 0.8]],
        [[0.8, 0.1, 0.1], [0.8, 0.1, 0.1], [0.8, 0.1, 0.1]],
    ])
    p = np.stack([align_positions(x, listing) for x in p_slot])
    assert np.allclose(p[0, 0], [0.1, 0.1, 0.8])

    flip = modality_flip(p)
    assert flip.shape == (3,)
    assert np.allclose(flip, [0.0, 0.5, 0.5])

    tv = modality_tv(p)
    assert tv.shape == (3,)
    assert np.isclose(tv[0], 0.0)
    assert tv[1] > 0.0
    assert np.isclose(modality_instability(p), 0.5)


def test_align_positions_rejects_a_short_listing():
    with pytest.raises(ValueError):
        align_positions([0.5, 0.5], [0])


def test_flip_and_tv_between():
    a = np.array([0.8, 0.1, 0.1])
    b = np.array([0.1, 0.1, 0.8])
    assert flip_between(a, b) == 1.0
    assert tv_between(a, b) == pytest.approx(0.7)
    assert tv_between(a, a) == 0.0


def test_logmean_of_identical_distributions_is_the_same():
    p = np.array([[0.7, 0.2, 0.1], [0.7, 0.2, 0.1]])
    assert np.allclose(logmean(p), p[0])
    assert np.isclose(logmean(np.array([[0.1, 0.1, 0.8], [0.2, 0.7, 0.1]])).sum(), 1.0)


def test_dual_order_fuse_endpoints_and_midpoint():
    student = np.array([0.6, 0.3, 0.1])
    teacher = np.array([0.2, 0.2, 0.6])
    assert np.allclose(dual_order_fuse(student, teacher, 0.0), student)
    assert np.allclose(dual_order_fuse(student, teacher, 1.0), teacher)
    assert np.allclose(
        dual_order_fuse(student, teacher, 0.5),
        logmean(np.stack([student, teacher])),
    )
    with pytest.raises(ValueError):
        dual_order_fuse(student, teacher, 1.5)


# ---- prompt placement ----------------------------------------------------

def _user(text: str = "Question: What?\nOptions:\nA. red\nAnswer:") -> str:
    return f"State:\n{VISUAL_MARK.format(IMAGE)}\n{text}"


def _render(placement, user: str):
    from anyjev.backends.hf_vlm import HFVLMBackend

    seen = {}

    class FakeProcessor:
        chat_template = ""

        def apply_chat_template(self, messages, **kwargs):
            seen["messages"] = messages
            return "RENDERED"

    backend = object.__new__(HFVLMBackend)
    backend.processor = FakeProcessor()
    backend.tokenizer = types.SimpleNamespace(chat_template="")
    backend._pending, backend._next_id, backend._image_cache = {}, 0, {}
    backend._load = lambda path: path
    if placement is not None:
        backend.image_placement = placement
    prompt, marker = backend.render_chat_parts(PromptSpec(system="sys", user=user))
    assert prompt == "RENDERED" and marker
    return seen["messages"][1]["content"]


def test_default_and_prefix_placements_put_the_image_first():
    for placement in (None, "prefix"):
        content = _render(placement, _user())
        assert [part["type"] for part in content] == ["image", "text"]
        assert content[0]["image"] == IMAGE
        assert VISUAL_MARK.format(IMAGE) not in content[1]["text"]
        assert "Question: What?" in content[1]["text"]


def test_suffix_placement_puts_the_image_last():
    content = _render("suffix", _user())
    assert [part["type"] for part in content] == ["text", "image"]
    assert content[1]["image"] == IMAGE
    assert "Question: What?" in content[0]["text"]
    assert VISUAL_MARK.format(IMAGE) not in content[0]["text"]


def test_split_placement_puts_the_image_between_the_text_parts():
    user = (
        f"State:\n{VISUAL_MARK.format(IMAGE)}\n"
        f"Instruction{IMAGE_SPLIT}Question: What?\nOptions:\nA. red\nAnswer:"
    )
    content = _render("split", user)
    assert [part["type"] for part in content] == ["text", "image", "text"]
    assert content[0]["text"].endswith("Instruction")
    assert content[2]["text"].startswith("Question: What?")
    joined = content[0]["text"] + content[2]["text"]
    assert IMAGE_SPLIT not in joined


def test_split_placement_requires_the_sentinel():
    with pytest.raises(ValueError, match="IMAGE_SPLIT"):
        _render("split", _user())


def test_invalid_placement_is_rejected():
    with pytest.raises(ValueError, match="image_placement"):
        _render("middle", _user())


def _render_token(position, user: str):
    from anyjev.backends.hf_vlm import HFVLMBackend

    seen = {}

    class FakeProcessor:
        chat_template = ""

        def apply_chat_template(self, messages, **kwargs):
            seen["messages"] = messages
            return "RENDERED"

    backend = object.__new__(HFVLMBackend)
    backend.processor = FakeProcessor()
    backend.tokenizer = FakeTokenizer()
    backend._pending, backend._next_id, backend._image_cache = {}, 0, {}
    backend._load = lambda path: path
    backend.image_placement = "token"
    backend.image_position = position
    backend.render_chat_parts(PromptSpec(system="sys", user=user))
    return seen["messages"][1]["content"]


def test_token_placement_splits_at_a_token_boundary():
    user = (f"State:\n{VISUAL_MARK.format(IMAGE)}\n"
            "Question: What color?\nOptions:\nA. red\nB. blue\nAnswer:")
    cleaned = "\n".join(
        line for line in VISUAL_MARK_RE.sub("", user).split("\n") if line.strip())

    first = _render_token(0.0, user)
    assert [part["type"] for part in first] == ["image", "text"]
    last = _render_token(1.0, user)
    assert [part["type"] for part in last] == ["text", "image"]

    middle = _render_token(0.5, user)
    assert [part["type"] for part in middle] == ["text", "image", "text"]
    assert middle[0]["text"] + middle[2]["text"] == cleaned
    assert IMAGE_SPLIT not in middle[0]["text"] + middle[2]["text"]


def test_move_image_block_moves_a_contiguous_block():
    ids = [1, 9, 9, 2, 3, 4, 5, 6]
    assert _move_image_block(ids, 9, [5, 6], after=True) == [1, 2, 3, 4, 5, 6, 9, 9]
    assert _move_image_block(ids, 9, [3, 4], after=False) == [1, 2, 9, 9, 3, 4, 5, 6]
    with pytest.raises(ValueError):
        _move_image_block([1, 2, 3], 9, [2], after=False)
    with pytest.raises(ValueError):
        _move_image_block(ids, 9, [7], after=True)


def test_move_image_block_fraction():
    ids = [1, 9, 9, 2, 3, 4, 5, 6]
    assert _move_image_block_fraction(ids, 9, 0.0) == [9, 9, 1, 2, 3, 4, 5, 6]
    assert _move_image_block_fraction(ids, 9, 1.0) == [1, 2, 3, 4, 5, 6, 9, 9]
    assert _move_image_block_fraction(ids, 9, 0.5) == [1, 2, 3, 9, 9, 4, 5, 6]


def test_move_image_block_fraction_can_span_multiple_images():
    ids = [1, 9, 7, 9, 2, 3]
    assert _move_image_block_fraction(ids, 9, 1.0, allow_gaps=True) == [1, 2, 3, 9, 7, 9]
    assert _move_image_block_fraction(ids, 9, 0.0, allow_gaps=True) == [9, 7, 9, 1, 2, 3]
    with pytest.raises(ValueError, match="contiguous"):
        _move_image_block_fraction(ids, 9, 0.5)


def test_move_image_block_text_can_span_multiple_images():
    class CharTokenizer:
        def decode(self, ids):
            return "".join(chr(i) for i in ids)

        def encode(self, text, add_special_tokens=False):
            return [ord(ch) for ch in text]

    ids = [ord("a"), 9, ord("x"), 9, ord("b"), ord("?")]
    moved = _move_image_block_text(ids, 9, "?", CharTokenizer(), after=False,
                                   allow_gaps=True)
    assert moved == [ord("a"), ord("b"), 9, ord("x"), 9, ord("?")]
    with pytest.raises(ValueError, match="contiguous"):
        _move_image_block_text(ids, 9, "?", CharTokenizer(), after=False)


def test_token_placement_requires_a_position():
    from anyjev.backends.hf_vlm import HFVLMBackend

    backend = object.__new__(HFVLMBackend)
    backend.processor = types.SimpleNamespace(chat_template="")
    backend.tokenizer = FakeTokenizer()
    backend._pending, backend._next_id, backend._image_cache = {}, 0, {}
    backend._load = lambda path: path
    backend.image_placement = "token"
    with pytest.raises(ValueError, match="image_position"):
        backend.render_chat_parts(PromptSpec(system="sys", user=_user()))


# ---- readout integration --------------------------------------------------

class _PlantedVisualBackend(FakeBackend):
    """A fake that moves mass to slot B when the placement is suffix."""

    def __init__(self, placement: str):
        super().__init__(content=lambda state, opt: 2.0 if opt == "red" else 0.0)
        self.placement = placement

    def render_chat_parts(self, spec):
        user = VISUAL_MARK_RE.sub("", spec.user)
        return f"PLACEMENT={self.placement}\n{user}", ""

    def next_token_logprobs(self, prompts, token_ids):
        out = super().next_token_logprobs(prompts, token_ids)
        biased = []
        for prompt, lp, ids in zip(prompts, out, token_ids):
            bias = np.zeros(len(ids))
            if "PLACEMENT=suffix" in prompt:
                bias[1] = 3.0
            biased.append(lp + bias)
        return biased


def test_decider_readout_changes_with_the_planted_placement():
    question = Question.choice("What color?", ["red", "blue"], name="color")
    state = VisualState(text="a red square", images=(IMAGE,))
    prefix = Decider(_PlantedVisualBackend("prefix"), level="raw", prior="none",
                     shared_prefix=False).decide(state, [question])["color"]
    suffix = Decider(_PlantedVisualBackend("suffix"), level="raw", prior="none",
                     shared_prefix=False).decide(state, [question])["color"]
    assert prefix.argmax == "red"      # the planted content winner
    assert suffix.argmax == "blue"     # the suffix bias is larger
    assert np.isclose(prefix.probs.sum(), 1.0)
    assert np.isclose(suffix.probs.sum(), 1.0)

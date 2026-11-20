"""Visual states and the backend prompt-rendering hook.

The unit tests run on numpy alone. The engine test loads a real VLM and is skipped
unless `ANYJEV_VLM_ENGINE=1` (and a GPU) are available.
"""
from __future__ import annotations

import types

import numpy as np
import pytest

from anyjev import Decider, Question, VisualState
from anyjev.backends.fake import FakeBackend
from anyjev.readout import PromptSpec
from anyjev.state import VISUAL_MARK, render_state


def test_visual_state_renders_image_markers_before_the_text():
    out = render_state(VisualState(text="a red square", images=("/tmp/a.jpg", "/tmp/b.jpg")))
    assert VISUAL_MARK.format("/tmp/a.jpg") in out
    assert VISUAL_MARK.format("/tmp/b.jpg") in out
    assert out.endswith("a red square")


def test_visual_state_without_images_is_just_text():
    assert render_state(VisualState(text="plain")) == "plain"


def test_decider_uses_the_backends_renderer_when_it_has_one():
    class VisualFake(FakeBackend):
        def __init__(self):
            super().__init__(lambda state, opt: 2.0 if opt == "billing" else 0.0)
            self.rendered: list[str] = []

        def render_chat_parts(self, spec):
            self.rendered.append(spec.user)
            return spec.user, ""

    be = VisualFake()
    q = Question.choice("Which handler?", ["billing", "technical"], name="route")
    d = Decider(be, shared_prefix=False).decide(
        VisualState(text="my card failed", images=("/tmp/ticket.jpg",)), [q], level="L0")["route"]
    assert VISUAL_MARK.format("/tmp/ticket.jpg") in be.rendered[0]
    assert d.level == "L0"
    assert abs(float(np.sum(d.probs)) - 1.0) < 1e-9


def test_hf_vlm_puts_the_image_first_and_leaves_no_marker_in_the_text():
    from anyjev.backends.hf_vlm import _ID_MARK, HFVLMBackend

    seen = {}

    class FakeProcessor:
        chat_template = ""

        def apply_chat_template(self, messages, **kwargs):
            seen["messages"] = messages
            seen["kwargs"] = kwargs
            return "RENDERED"

    be = object.__new__(HFVLMBackend)
    be.processor = FakeProcessor()
    be.tokenizer = types.SimpleNamespace(chat_template="")
    be._pending, be._next_id, be._image_cache = {}, 0, {}
    be._load = lambda path: path                     # no PIL needed in the unit test

    spec = PromptSpec(system="sys", user="State:\n" + VISUAL_MARK.format("/tmp/x.jpg")
                      + "\nQuestion: What?\nOptions:\nA. red\nAnswer:")
    prompt, marker = be.render_chat_parts(spec)
    assert prompt == "RENDERED" and marker.startswith(_ID_MARK)
    content = seen["messages"][1]["content"]
    assert content[0] == {"type": "image", "image": "/tmp/x.jpg"}
    assert VISUAL_MARK.format("/tmp/x.jpg") not in content[1]["text"]
    assert "Question: What?" in content[1]["text"]


def test_hf_vlm_wraps_text_for_a_template_that_indexes_content_parts():
    from anyjev.backends.hf_vlm import HFVLMBackend

    seen = {}

    class FakeProcessor:
        chat_template = (
            "{{ message['content'][0]['text'] }}"
            "{% for content in message['content'] | selectattr('type', 'equalto', 'text') %}"
            "{{ content['text'] }}{% endfor %}"
        )

        def apply_chat_template(self, messages, **kwargs):
            seen["messages"] = messages
            return "RENDERED"

    be = object.__new__(HFVLMBackend)
    be.processor = FakeProcessor()
    be.tokenizer = types.SimpleNamespace(chat_template="")
    be._pending, be._next_id, be._image_cache = {}, 0, {}
    be._load = lambda path: path

    spec = PromptSpec(system="sys", user="Question: What?\nOptions:\nA. red\nAnswer:")
    be.render_chat_parts(spec)
    messages = seen["messages"]
    assert messages[0]["content"] == [{"type": "text", "text": "sys"}]
    assert messages[1]["content"] == [{"type": "text", "text": spec.user}]


@pytest.mark.engine
def test_hf_vlm_engine_smoke(tmp_path):
    import os

    if os.environ.get("ANYJEV_VLM_ENGINE") != "1":
        pytest.skip("set ANYJEV_VLM_ENGINE=1 to run the VLM engine smoke")
    pytest.importorskip("torch")
    pytest.importorskip("PIL")
    from PIL import Image

    from anyjev.backends.hf_vlm import HFVLMBackend

    image = tmp_path / "red.png"
    Image.new("RGB", (64, 64), (200, 30, 30)).save(image)
    model = os.environ.get("ANYJEV_VLM_MODEL", "Qwen/Qwen3-VL-2B-Instruct")
    be = HFVLMBackend(model, device="cuda", batch_size=1, max_pixels=224 * 224)
    q = Question.choice("What is the dominant color?", ["red", "blue"], name="color")
    d = Decider(be, shared_prefix=False).decide(
        VisualState(images=(str(image),)), [q], level="L0")["color"]
    assert d.level == "L0" and abs(float(np.sum(d.probs)) - 1.0) < 1e-6
    assert d.diagnostics["permutations"] == 2

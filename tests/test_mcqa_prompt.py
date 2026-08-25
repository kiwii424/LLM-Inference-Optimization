"""The evaluation prompt and its guard against demonstration leakage."""

import pytest

from llmperf.mcqa import prompt

ITEM = {"question_id": 1, "question": "Which stain marks amyloid?",
        "opa": "Congo red", "opb": "PAS", "opc": "Giemsa", "opd": "Silver",
        "answer": "A"}


def test_render_places_options_in_order():
    text = prompt.render(ITEM)
    assert "A. Congo red" in text
    assert "B. PAS" in text
    assert "C. Giemsa" in text
    assert "D. Silver" in text
    assert text.index("A. Congo red") < text.index("D. Silver")


def test_prompt_ends_at_the_answer_marker():
    """The model continues from here, so the marker must be the last thing."""
    assert prompt.render(ITEM).endswith(prompt.RESPONSE_MARKER)


def test_template_hash_is_stable():
    assert prompt.template_hash() == prompt.template_hash()
    assert len(prompt.template_hash()) == 16


def test_template_is_raw_text_not_a_chat_template():
    """Both engines receive the identical string; no chat markup allowed."""
    assert "<|" not in prompt.TEMPLATE
    assert "{question}" in prompt.TEMPLATE


def test_demo_leak_is_detected():
    leaked = [{"question_id": 99, "question": prompt.DEMO_QUESTIONS[0]}]
    assert prompt.demo_overlap(leaked) == [99]
    with pytest.raises(ValueError):
        prompt.assert_no_demo_leak(leaked)


def test_demo_check_ignores_case_and_padding():
    leaked = [{"question_id": 7, "question": "  RBC CONTAINS?  "}]
    assert prompt.demo_overlap(leaked) == [7]


def test_clean_split_passes():
    prompt.assert_no_demo_leak([ITEM])


def test_six_demonstrations():
    assert len(prompt.DEMO_QUESTIONS) == 6
    for question in prompt.DEMO_QUESTIONS:
        assert question in prompt.TEMPLATE

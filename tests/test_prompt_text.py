import numpy as np
from PIL import Image, ImageDraw, ImageFont

from gaming_agent import prompt_text


def test_adjacent_dashes_do_not_create_empty_words(monkeypatch):
    monkeypatch.setattr(prompt_text, "_word", lambda mask: "—" if mask.shape[1] == 2 else None)
    row = np.ones((8, 13), dtype=bool)
    assert list(prompt_text._split_dashes(row, [[(0, 3), (4, 6), (7, 9), (10, 13)]])) == [
        [(0, 3)], [(10, 13)]
    ]


def test_continue_does_not_override_level_up_reward():
    image = Image.new("RGB", (160, 32), "#555555")
    ImageDraw.Draw(image).text((10, 10), "LEVEL UP — CONTINUE", fill="white")
    assert prompt_text.classify_prompt(np.asarray(image)) == "reward"


def test_continue_does_not_override_separate_reward_text():
    image = Image.new("RGB", (160, 44), "#555555")
    draw = ImageDraw.Draw(image)
    draw.text((10, 6), "LEVEL UP", fill="white")
    draw.text((10, 24), "CONTINUE", fill="white")
    assert prompt_text.classify_prompt(np.asarray(image)) == "reward"


def test_continue_without_reward_is_a_retry_cue():
    image = Image.new("RGB", (112, 32), "#555555")
    ImageDraw.Draw(image).text((10, 10), "CONTINUE", fill="white")
    assert prompt_text.classify_prompt(np.asarray(image)) == "retry"


def test_claim_words_with_reward_are_distinct_from_retry_and_reward():
    for label in ("Claim Bonus", "Collect Reward", "Redeem Bonus"):
        image = Image.new("RGB", (112, 44), "#555555")
        draw = ImageDraw.Draw(image)
        draw.text((10, 6), label, fill="white")
        draw.text((10, 24), "CONTINUE", fill="white")
        assert prompt_text.classify_prompt(np.asarray(image)) == "claim"


def test_retry_overrides_reward_text_in_either_order():
    for labels in (("BONUS +50", "RETRY"), ("RETRY", "BONUS +50")):
        image = Image.new("RGB", (112, 44), "#555555")
        draw = ImageDraw.Draw(image)
        for y, label in zip((6, 24), labels):
            draw.text((10, y), label, fill="white")
        assert prompt_text.classify_prompt(np.asarray(image)) == "retry"


def test_prompt_reader_handles_pillow_without_scalable_default_font(monkeypatch):
    image = Image.new("RGB", (112, 35), "#555555")
    ImageDraw.Draw(image).text((10, 10), "BONUS +50", fill="white")
    load_default = ImageFont.load_default

    def legacy_load_default():
        return load_default()

    prompt_text._templates.cache_clear()
    prompt_text._word_templates.cache_clear()
    monkeypatch.setattr(ImageFont, "load_default", legacy_load_default)
    try:
        assert prompt_text.classify_prompt(np.asarray(image)) == "reward"
    finally:
        prompt_text._templates.cache_clear()
        prompt_text._word_templates.cache_clear()

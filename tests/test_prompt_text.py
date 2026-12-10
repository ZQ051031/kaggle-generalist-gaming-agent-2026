import numpy as np
from PIL import Image, ImageDraw, ImageFont

from gaming_agent import prompt_text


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

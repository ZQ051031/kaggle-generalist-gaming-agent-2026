import re
from functools import lru_cache
from string import ascii_letters, digits

import numpy as np
from PIL import Image, ImageDraw, ImageFont


RETRY = re.compile(r"\b(?:retry|try again|restart|game over)\b")
CONTINUE = re.compile(r"\bcontinue\b")
REWARD = re.compile(r"\b(?:bonus|reward|combo|level up)\b")
BONUS_AMOUNT = re.compile(r"^\+\d+$", re.MULTILINE)
CLAIM = re.compile(r"\b(?:claim|collect|redeem)\b")
GLYPH_SIZE = (8, 12)
WORDS = ("retry", "restart", "continue", "try", "again", "game", "over",
         "bonus", "reward", "combo", "level", "up", "claim", "collect", "redeem", "—")


def _spans(occupied):
    edges = np.flatnonzero(np.diff(np.pad(occupied, (1, 1))))
    return zip(edges[::2], edges[1::2])


def _glyph(mask, size=GLYPH_SIZE):
    rows = np.flatnonzero(mask.any(axis=1))
    cropped = mask[rows[0]:rows[-1] + 1]
    pixels = Image.fromarray(cropped.astype(np.uint8) * 255)
    return np.asarray(pixels.resize(size, Image.Resampling.BILINEAR), dtype=np.float32) / 255


def _default_fonts():
    try:
        return tuple(ImageFont.load_default(size=size) for size in (10, 16))
    except TypeError:
        return (ImageFont.load_default(),)


@lru_cache(maxsize=1)
def _templates():
    letters, glyphs = [], []
    for font in _default_fonts():
        for letter in ascii_letters + digits + "+":
            canvas = Image.new("L", (24, 24))
            ImageDraw.Draw(canvas).text((2, 0), letter, font=font, fill=255)
            mask = np.asarray(canvas) > 100
            columns = np.flatnonzero(mask.any(axis=0))
            letters.append(letter.lower())
            glyphs.append(_glyph(mask[:, columns[0]:columns[-1] + 1]))
    return letters, np.asarray(glyphs)


@lru_cache(maxsize=1)
def _word_templates():
    templates = []
    for font in _default_fonts():
        for word in WORDS:
            for spelling in (word, word.upper(), word.title()):
                canvas = Image.new("L", (96, 24))
                try:
                    ImageDraw.Draw(canvas).text((2, 0), spelling, font=font, fill=255)
                except UnicodeEncodeError:
                    continue
                for threshold in (65, 115):
                    mask = np.asarray(canvas) > threshold
                    columns = np.flatnonzero(mask.any(axis=0))
                    cropped = mask[:, columns[0]:columns[-1] + 1]
                    templates.append((word, cropped.shape[1] / mask.any(axis=1).sum(),
                                      _glyph(cropped, (32, 12))))
    words, ratios, masks = zip(*templates)
    return words, np.asarray(ratios), np.asarray(masks)


def _word(mask):
    words, ratios, templates = _word_templates()
    ratio = mask.shape[1] / mask.any(axis=1).sum()
    distance = np.abs(templates - _glyph(mask, (32, 12))).mean(axis=(1, 2))
    distance += .2 * np.abs(np.log(ratios / ratio))
    best = distance.argmin()
    return words[best] if distance[best] <= .14 else None


def _lines(mask):
    for top, bottom in _spans(mask.any(axis=1)):
        if not 4 <= bottom - top <= 48:
            continue
        row = mask[top:bottom]
        spans = list(_spans(row.any(axis=0)))
        if not 2 <= len(spans) <= 64:
            continue
        if word := _word(row[:, spans[0][0]:spans[-1][1]]):
            yield word
            continue
        letters, templates = _templates()
        space = max(2, round((bottom - top) * .33))
        groups = [[spans[0]]]
        for start, end in spans[1:]:
            if start - groups[-1][-1][1] >= space:
                groups.append([])
            groups[-1].append((start, end))
        text = []
        for group in _split_dashes(row, groups):
            word = _word(row[:, group[0][0]:group[-1][1]])
            if word is None:
                chars = []
                for start, end in group:
                    distances = np.abs(templates - _glyph(row[:, start:end])).mean(axis=(1, 2))
                    index = distances.argmin()
                    chars.append(letters[index] if distances[index] <= .18 else "?")
                word = "".join(chars)
            text.append(word)
        yield " ".join(text)


def _split_dashes(row, groups):
    for group in groups:
        start = 0
        for index, (left, right) in enumerate(group):
            if index and index < len(group) - 1 and _word(row[:, left:right]) == "—":
                if start < index:
                    yield group[start:index]
                start = index + 1
        yield group[start:]


def _label_lines(image):
    if min(image.shape[:2]) < 4:
        return
    light = image.max(axis=2).astype(np.int16)
    contrast = light - int(np.median(light))
    for threshold in (38, 95, -38):
        mask = contrast * (1 if threshold > 0 else -1) > abs(threshold)
        if .005 <= mask.mean() <= .45:
            yield _lines(mask)


def read_claim_label(image):
    labels = []
    for lines in _label_lines(image):
        texts = [text for text in lines if CLAIM.search(text) or CONTINUE.search(text)
                 or REWARD.search(text) or BONUS_AMOUNT.fullmatch(text)]
        if texts and all("?" not in text for text in texts):
            labels.append(" ".join(texts))
    return max(labels, key=len, default=None)


def classify_prompt(image, *, button=False):
    claim = reward = continuation = retry = False
    for lines in _label_lines(image):
        if button:
            label = "\n".join(lines)
            amount = BONUS_AMOUNT.search(label) is not None
            reward |= amount
            claim |= amount and (CLAIM.search(label) is not None or CONTINUE.search(label) is not None)
            lines = (label.replace("\n", " "),)
        for text in lines:
            reward_line = REWARD.search(text) is not None or BONUS_AMOUNT.fullmatch(text) is not None
            claim |= reward_line and CLAIM.search(text) is not None
            reward |= reward_line
            retry |= RETRY.search(text) is not None
            continuation |= CONTINUE.search(text) is not None
    if claim:
        return "claim"
    if retry:
        return "retry"
    return "reward" if reward else "retry" if continuation else None

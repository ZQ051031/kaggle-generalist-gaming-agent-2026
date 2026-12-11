from dataclasses import dataclass
from io import BytesIO

import numpy as np
from PIL import Image

from .controls import ARROWS
from .prompt_text import classify_prompt, read_claim_label
from .protocol import field
from .vision import thumbnail


@dataclass(frozen=True, slots=True)
class Button:
    x: float
    y: float
    width: float
    height: float
    rank: float


def buttons(image):
    h, w = image.shape[:2]
    light = image.astype(np.int16).max(axis=2)
    edges = np.diff(light, axis=0)
    sides = np.pad(np.abs(np.diff(light, axis=1)), ((0, 0), (1, 0)))
    lines = []
    for mask in (edges >= 10, edges <= -10):
        padded = np.pad(mask, ((0, 0), (1, 1)))
        ys, xs = np.nonzero(padded[:, 1:] != padded[:, :-1])
        for y, x0, x1 in zip(ys[::2] + 1, xs[::2], xs[1::2]):
            if (.22 * h <= y <= .88 * h and .09 * w <= x1 - x0 <= .58 * w
                    and abs((x0 + x1) / w - 1) <= .56):
                lines.append((y, x0, x1))
    lines.sort()
    candidates = []
    for i, (y0, x0, x1) in enumerate(lines):
        for y1, a, b in lines[i + 1:]:
            if y1 - y0 > .18 * h:
                break
            if y1 - y0 < max(3, .035 * h) or max(abs(a - x0), abs(b - x1)) > .03 * w:
                continue
            left, right = max(a, x0), min(b, x1)
            vertical = sides[y0:y1, :]
            side_strength = min((vertical[:, max(0, x - 2):x + 3].max(axis=1) >= 10).mean()
                                for x in (left, right))
            if side_strength < .60:
                continue
            inner = light[y0 + 1:y1 - 1, left + 2:right - 2]
            if inner.size < 5:
                continue
            text = (inner > np.median(inner) + 14).mean()
            if not .018 <= text <= .65:
                continue
            x, y = (left + right) / (2 * w), (y0 + y1) / (2 * h)
            rank = 2 - 3 * abs(x - .5) - .65 * abs(y - .5) + min(.25, text) + side_strength
            candidates.append(Button(x, y, (right - left) / w, (y1 - y0) / h, rank))
    unique = []
    for button in sorted(candidates, key=lambda b: -b.rank):
        if not any(abs(button.x - b.x) < .04 and abs(button.y - b.y) < .045 for b in unique):
            unique.append(button)
    if len(unique) >= 2:
        first = min(unique, key=lambda b: b.y)
        stack = [b for b in unique if abs(b.x - first.x) < .05 and abs(b.width - first.width) < .07]
        if len(stack) >= 2:
            unique.sort(key=lambda b: (b not in stack, b.y if b in stack else -b.rank))
    return unique[:8]


def _difference(a, b):
    if a is None or a.shape != b.shape:
        return None
    return float((np.max(np.abs(a.astype(np.int16) - b), axis=2) > 22).mean())


def _new_text_row(previous, image):
    if previous is None or previous.shape != image.shape:
        return None
    h, w = image.shape[:2]
    start, stop = h // 10, h - h // 10
    brighter = (image[start:stop].astype(np.int16) - previous[start:stop]).max(axis=2) > 12
    for y in np.flatnonzero(brighter.sum(axis=1) >= .16 * w):
        columns = np.flatnonzero(brighter[y])
        if np.count_nonzero(np.diff(columns) > 1) >= 5:
            return y + start, columns
    return None


def _button_slices(shape, button, margin=0):
    h, w = shape[:2]
    x, y = button.x * w, button.y * h
    dx, dy = button.width * w / 2 + margin, button.height * h / 2 + margin
    return (slice(max(0, round(y - dy)), round(y + dy)),
            slice(max(0, round(x - dx)), round(x + dx)))


def _button_region(image, button, margin=0):
    return image[_button_slices(image.shape, button, margin)]


def _caption_changed(changed):
    rows, columns = np.nonzero(changed)
    if not rows.size:
        return False
    height = rows[-1] - rows[0] + 1
    columns = np.unique(columns)
    width = columns[-1] - columns[0] + 1
    return (height <= .18 * changed.shape[0] and width >= 3 * height
            and np.count_nonzero(np.diff(columns) > 1) >= 3)


def _probe_reacted(before, after, candidates, key):
    if before.shape != after.shape:
        return False
    changed = np.max(np.abs(before.astype(np.int16) - after), axis=2) > 22
    panel_changed = highlight_changed = False
    for button in candidates:
        panel = changed[_button_slices(before.shape, button, margin=2)]
        panel_changed |= panel.any()
        highlight_changed |= panel.size > 0 and panel.mean() >= .5
        panel[:] = False
    if key in ARROWS and highlight_changed:
        outside_highlight = changed.copy()
        for button in candidates:
            outside_highlight[_button_slices(before.shape, button, margin=4)] = False
        if _caption_changed(outside_highlight):
            return False
    if changed.mean() >= .007:
        return True
    if not panel_changed:
        return False
    for button in candidates:
        changed[_button_slices(before.shape, button, margin=4)] = False
    return changed.mean() >= .003


def _button_label_changed(before, after, button):
    if before is None or before.shape != after.shape:
        return False
    masks = []
    for image in (before, after):
        region = _button_region(image, button).max(axis=2)
        label = region[1:-1, 2:-2]
        if not label.size:
            return False
        masks.append(label > np.median(label) + 14)
    union = np.count_nonzero(masks[0] | masks[1])
    return bool(union and np.count_nonzero(masks[0] ^ masks[1]) > .35 * union)


def _button_choice(button):
    return ("click", round(button.x / .04), round(button.y / .04))


def _claim_label(image, button, jpeg):
    region = _button_region(image, button)
    if jpeg is not None:
        try:
            with Image.open(BytesIO(jpeg)) as frame:
                if frame.width * frame.height <= 8_400_000:
                    rows, cols = _button_slices((frame.height, frame.width), button)
                    region = np.asarray(frame.crop((cols.start, rows.start, cols.stop, rows.stop)).convert("RGB"))
        except (OSError, TypeError, ValueError, Image.DecompressionBombError):
            pass
    interior = region[1:-1, 2:-2]
    label = interior.max(axis=2)
    mask = label > np.median(label) + 22 if label.size else None
    try:
        return read_claim_label(interior), mask
    except Exception:
        return None, mask


def _claim_label_changed(before, after):
    before_text, before_mask = before
    after_text, after_mask = after
    if before_text and after_text:
        return before_text != after_text
    if before_mask is None or after_mask is None:
        return False
    if before_mask.shape != after_mask.shape:
        masks = []
        for mask in (before_mask, after_mask):
            rows, cols = np.nonzero(mask)
            if not rows.size:
                return False
            trimmed = mask[rows.min():rows.max() + 1, cols.min():cols.max() + 1]
            masks.append(np.asarray(Image.fromarray(trimmed).resize((192, 48), Image.Resampling.NEAREST)))
        before_mask, after_mask = masks
    changed = np.count_nonzero(before_mask ^ after_mask)
    return changed > .015 * before_mask.size


def _read_prompt(image, **options):
    try:
        return classify_prompt(image, **options)
    except Exception:
        return None


class MenuNavigator:
    def __init__(self, brief):
        self.start = brief.controls.keys_for("start")
        self.restart = brief.controls.keys_for("restart")
        self.click, self.any_key = brief.controls.click, brief.controls.any_key
        self.keys = brief.keys
        self.gameplay_keys = tuple(key for key in brief.controls.keys_for("gameplay")
                                   if key not in self.start and key not in self.restart)
        self.started = False
        self.state = "loading"
        self.previous = self.anchor = None
        self.title = self.prompt = None
        self.playfield = None
        self.keyboard_entry = None
        self.probe = None
        self.unresponsive = self.reactive_field = None
        self.quiet = 0
        self.turn = 0
        self.tried = set()
        self.pending = None
        self.clicked_frame = None
        self.worked = {}
        self.claimed = {}
        self.activity_frame = None
        self.active_frames = self.stalled_frames = 0
        self.stall_baseline = []
        self.stall_probe = None

    def _restart_if_stalled(self, image, actions, last_action):
        if not self.restart or not self.gameplay_keys:
            return None
        if self.stall_probe is not None:
            turn, keys = self.stall_probe
            refused = self.turn == turn + 1 and field(last_action, "ok") is False
            if refused or not any(
                frame.shape == image.shape
                and np.count_nonzero(np.max(np.abs(frame - image), axis=2) > 22) < 4
                for frame in self.stall_baseline
            ):
                self.stall_probe = None
                self.stall_baseline.clear()
                self.stalled_frames = 0
                self.activity_frame = image
                return None
            if self.turn - turn < 3:
                return actions.make("wait", duration_ms=150)
            if keys:
                self.stall_probe = self.turn, keys[1:]
                return keys[0]
            self.stall_probe = None
            self.stall_baseline.clear()
            self.active_frames = 0
            for key in self.restart:
                if action := actions.key(key):
                    self.pending = self.turn, ("key", key), "playing"
                    return action
            return None
        motion = _difference(self.activity_frame, image)
        if motion is None or motion >= .012:
            self.activity_frame = image
            self.stalled_frames = 0
            self.stall_baseline.clear()
            if motion is not None:
                self.active_frames = min(3, self.active_frames + 1)
            return None
        self.stalled_frames += 1
        if self.active_frames < 3 or self.stalled_frames < 20:
            return None
        wait = actions.make("wait", duration_ms=150)
        probes = tuple(action for key in self.gameplay_keys if (action := actions.key(key)))
        if wait is None or not probes:
            return None
        self.stall_baseline.append(image.astype(np.int16))
        if len(self.stall_baseline) < 5:
            return wait
        self.stall_probe = self.turn, probes[1:]
        return probes[0]

    def step(self, image, actions, jpeg=None, last_action=None):
        self.turn += 1
        previous = self.previous
        motion = _difference(previous, image)
        self.previous = image
        self.quiet = self.quiet + 1 if motion is not None and motion < .007 else 0
        if (self.started or self.probe is not None) and self.restart:
            if self.prompt is not None:
                y, columns, text = self.prompt
                if previous.shape != image.shape or _difference(text, image[y, columns][None]) > .25:
                    self.prompt = None
            dimmed = motion is not None and motion >= .05 and (
                (previous.max(axis=2).astype(np.int16) - image.max(axis=2) > 12).mean() >= .05)
            if self.prompt is None and motion is not None and (0 < motion < .05 or dimmed):
                row = _new_text_row(previous, image)
                if row is not None:
                    y, columns = row
                    height = max(8, image.shape[0] // 9)
                    label = image[max(0, y - height):y + height + 1,
                                  max(0, columns[0] - height):columns[-1] + height + 1]
                    if _read_prompt(label) not in ("reward", "claim"):
                        self.prompt = y, columns, image[y, columns][None]
                        self.quiet = 0
        if self.probe is not None:
            turn, frame, candidates, key = self.probe
            if _probe_reacted(frame, image, candidates, key):
                self.probe = None
                self.reactive_field = image
                if not self.started:
                    self.title, self.playfield = self.anchor, image
                self.started, self.state = True, "playing"
                self.tried.clear()
                self.anchor = image
                return None
            if self.turn - turn < 3:
                return actions.make("wait", duration_ms=150)
            self.probe = None
            self.unresponsive = image
        if self.pending and self.turn - self.pending[0] < 3:
            _, choice, source = self.pending
            if not self.started and source == "menu" and choice[0] == "key":
                delta = _difference(self.anchor, image)
                if self.keyboard_entry is None and delta is not None and delta > .08:
                    self.keyboard_entry = image
            return actions.make("wait", duration_ms=150)

        flat = np.bincount(image.max(axis=2).ravel(), minlength=256).max() > .27 * image.shape[0] * image.shape[1]
        candidates = []
        if flat or self.quiet >= 2:
            detailed = thumbnail(jpeg, 224) if flat and self.click and jpeg is not None else None
            button_image = image if detailed is None else detailed
            candidates = buttons(button_image)
            if not flat:
                candidates = [b for b in candidates if abs(b.x - .5) < .09 and b.width >= .24]
            playfield = self.playfield
            if not flat and not self.started and playfield is None and len(candidates) == 1:
                playfield = self.keyboard_entry
            if (playfield is not None and playfield.shape == image.shape
                    and (self.start or self.any_key) and not self.click):
                candidates = [b for b in candidates
                              if _difference(_button_region(playfield, b), _button_region(image, b)) > .08]
            if self.reactive_field is not None and self.reactive_field.shape == image.shape:
                candidates = [b for b in candidates if
                              _difference(_button_region(self.reactive_field, b), _button_region(image, b)) > .08]
            if self.started:
                classified = [(b, _read_prompt(_button_region(button_image, b, margin=2)[3:-3], button=True))
                              for b in candidates]
                claims = [b for b, role in classified if role == "claim"]
                self.claimed = {token: label for token, label in self.claimed.items()
                                if any(_button_choice(b) == token for b in claims)}
                candidates = [b for b, role in classified if role not in ("reward", "claim")]
                for button in claims:
                    if self.prompt is not None:
                        y, columns, _ = self.prompt
                        rows, cols = _button_slices(image.shape, button, margin=2)
                        if rows.start <= y < rows.stop and cols.start <= columns[0] and columns[-1] < cols.stop:
                            self.prompt = None
                    token = _button_choice(button)
                    label = _claim_label(image, button, jpeg)
                    if token not in self.claimed or _claim_label_changed(self.claimed[token], label):
                        click = actions.pointer("click", int(button.x * actions.width), int(button.y * actions.height))
                        if click:
                            self.claimed[token] = label
                            return click
        modal = bool(candidates) and (flat or self.quiet >= 2) and (
            self.click or self.quiet >= 2 or len(candidates) >= 2)
        if image.max() < 18:
            state = "loading"
        elif modal:
            state = ("paused" if self.started and len(candidates) >= 3 else
                     "dialog" if self.started else "menu")
        elif not self.started and (self.start or self.any_key):
            state = "menu"
        elif self.started and self.restart and self.quiet >= 5:
            title_delta = _difference(self.title, image)
            at_title = title_delta is not None and title_delta < .04
            state = "dialog" if self.prompt is not None or at_title else "playing"
        else:
            state = "playing"

        changed = _difference(self.anchor, image)
        next_menu = False
        if self.pending:
            _, choice, source = self.pending
            if modal and state == source and choice[0] == "click":
                next_menu = any(_button_choice(b) == choice and _button_label_changed(self.clicked_frame, image, b)
                                for b in candidates)
            if state == "menu" and not modal and source == "menu" and changed is not None and changed > .007:
                state = "playing"
                if (self.start or self.any_key) and changed > .08:
                    self.title = self.anchor
            if state == "playing" and changed is not None and changed > .012:
                self.worked[source] = choice
            self.pending = None

        if (modal and state in ("menu", "dialog", "paused") and self.quiet >= 2
                and (self.started or self.keyboard_entry is not None)):
            delta = _difference(self.unresponsive, image)
            if delta is None or delta >= .007:
                for key in self.gameplay_keys:
                    if probe := actions.key(key):
                        self.stall_probe = None
                        self.stall_baseline.clear()
                        self.probe = self.turn, image, candidates, key
                        return probe

        if state != self.state or next_menu:
            self.tried.clear()
            self.anchor = image
        elif self.turn % 60 == 0:
            self.tried.clear()
        self.state = state
        if state == "playing":
            if not self.started:
                self.playfield = image
            self.started = True
            return self._restart_if_stalled(image, actions, last_action)
        self.stall_probe = None
        self.stall_baseline.clear()
        if state == "loading":
            return actions.make("wait", duration_ms=150)

        choices = []
        def add_key(key):
            choices.append((("key", key), actions.key(key)))

        keys = self.start if state == "menu" else self.restart
        for key in keys:
            add_key(key)
        for b in candidates:
            choices.append((_button_choice(b),
                            actions.pointer("click", int(b.x * actions.width), int(b.y * actions.height))))
        if self.any_key and state == "menu":
            for key in self.keys:
                add_key(key)
        for key in (("Escape", "Enter", "Space") if state == "paused" else ("Enter", "Space", "Escape")):
            add_key(key)
        for key in self.keys:
            add_key(key)
        known = self.worked.get(state)
        if known is None:
            start = self.worked.get("menu")
            if start and (start[0] == "click" or (not candidates and (not keys or start[1] in keys))):
                known = start
        choices.sort(key=lambda choice: choice[0] != known)
        for token, action in choices:
            if action and token not in self.tried:
                self.tried.add(token)
                self.pending = self.turn, token, state
                self.clicked_frame = image if token[0] == "click" else None
                return action
        return None

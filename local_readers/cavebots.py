from io import BytesIO

import numpy as np
from PIL import Image


def screen_state(jpeg):
    with Image.open(BytesIO(jpeg)) as image:
        image.draft('RGB', (400, 225))
        frame = np.asarray(image.resize((320, 180), Image.Resampling.BILINEAR))
    hud = frame[164:, :, :].astype(np.int16)
    red, green, blue = hud.transpose(2, 0, 1)
    cyan = (green > 75) & (blue > 100) & (blue - red > 35)
    # The battle HUD has three separate cyan resource labels in the bottom bar.
    labels = (cyan[:, :42], cyan[:, 110:145], cyan[:, 216:255])
    if all(np.count_nonzero(label) >= 8 for label in labels):
        return 'playing'
    black = np.max(frame, axis=2) < 15
    if np.mean(black) > .65 and np.count_nonzero(frame[22:160, 90:230, 2] > 50) > 100:
        return 'menu'
    return 'unavailable'


class BattleClock:
    """Lower-bound survival estimate; does not award the victory bonus."""

    def __init__(self):
        self.timestamp = None
        self.started = None
        self.best = None
        self.result = None

    def read(self, elapsed, jpeg):
        if elapsed == self.timestamp:
            return self.result
        if self.timestamp is not None and elapsed < self.timestamp:
            self.started = None
        self.timestamp = elapsed
        if elapsed <= 0:
            self.result = {'state': 'loading', 'value': 0}
            return self.result
        state = screen_state(jpeg)
        value = 0
        if state == 'playing':
            if self.started is None:
                self.started = elapsed
            value = min(600, int(elapsed - self.started))
            self.best = max(self.best or 0, value)
        elif state == 'menu':
            self.started = None
            if self.best is None:
                self.best = 0
        else:
            self.started = None
            self.result = {'state': 'unavailable', 'reason': 'unrecognized Cavebots screen'}
            return self.result
        self.result = {'state': state, 'value': value, 'best_value': self.best,
                       'best_aggregation': 'max'}
        return self.result

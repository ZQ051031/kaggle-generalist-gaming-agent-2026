import io
import os
import sys
from pathlib import Path

import pytest
from PIL import Image, ImageDraw

from local_readers.cavebots import BattleClock, screen_state


def picture(battle):
    image = Image.new('RGB', (320, 180))
    draw = ImageDraw.Draw(image)
    if battle:
        draw.rectangle((0, 0, 319, 163), fill='#203f21')
        draw.rectangle((0, 164, 319, 179), fill='#201f20')
        for x in (8, 115, 220):
            draw.rectangle((x, 168, x + 18, 173), fill='#65b9d6')
    else:
        draw.rectangle((95, 50, 225, 66), fill='#42535c')
    data = io.BytesIO()
    image.save(data, format='JPEG')
    return data.getvalue()


def test_cavebots_menu_time_and_restarts_do_not_earn_survival():
    clock = BattleClock()
    menu = picture(False)
    battle = picture(True)
    assert screen_state(menu) == 'menu'
    assert screen_state(battle) == 'playing'
    assert clock.read(20, menu)['best_value'] == 0
    assert clock.read(21, battle)['value'] == 0
    assert clock.read(24.9, battle)['value'] == 3
    assert clock.read(25, menu)['best_value'] == 3
    assert clock.read(30, battle)['value'] == 0
    assert clock.read(32, battle)['best_value'] == 3


def test_public_bundle_hooks_and_reference_values(monkeypatch):
    dataset = os.environ.get('GGA_PUBLIC_DATA')
    if not dataset:
        pytest.skip('set GGA_PUBLIC_DATA to the extracted public dataset')
    dataset = Path(dataset)
    monkeypatch.syspath_prepend(str(dataset))
    from gga.scoring import floor_of, normalize
    from gga.spec import load_games
    from gga.state import instrument

    from local_readers import build_readers, register

    readers = build_readers()
    expected = {'asteroid_capitalist': (5760, 0), 'blarglike': (902, 1),
                'cavebots': (600, 0), 'off_line': (781, 0)}
    assert readers.keys() == expected.keys()
    for game, (reference, floor) in expected.items():
        hooks = instrument(readers[game], dataset / 'assets')
        assert len(hooks) == (0 if game == 'cavebots' else 1)
        config = load_games()[game].scoring
        assert (config['reference'], floor_of(config) or 0) == (reference, floor)
        assert normalize((reference + floor) / 2, reference, 'maximize', floor) == .5
        assert normalize(floor - 1, reference, 'maximize', floor) == 0
        assert normalize(reference + 1, reference, 'maximize', floor) == 1
    from gga.readers import READERS
    before = READERS.copy()
    with register():
        assert READERS == readers
        assert 'gga.readers.pause' in sys.modules
    assert READERS == before

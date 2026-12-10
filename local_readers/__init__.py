"""Unofficial local estimates for the four public sample games only."""

from contextlib import contextmanager
from types import ModuleType
from unittest.mock import patch
import sys


ASTEROID = 'Action/asteroid-capitalist/web_build/dist/app.js'
BLARGLIKE = 'Adventure/blarglike/web_build/html5game/Blarglike.js'
OFF_LINE = 'Racing/off-line/web_build/src/js/script.js'
CAVEBOTS = 'Strategy/cavebots/web_build/main.wasm'


def build_readers():
    from gga.state import Hook, Reader, reader_js

    asteroid = Hook(
        ASTEROID, '9e2953a511d63e12c5d0171b58750d8dce6f6f8660d184d558fbcfb80057fefb',
        replace=(
            ('var x={score:0};', 'var x={score:0};' + reader_js("""
                return {state: x.localScoreStarted ? 'playing' : 'menu', value: x.score};
            """)),
            ('x.score=0,t.type=', 'x.score=0,x.localScoreStarted=true,t.type='),
        ),
    )
    blarglike = Hook(
        BLARGLIKE, '99b7a2a6ed3fca7d63fd2b5b0fc235f1ffc8fa9362e118f80bc230706bd15a17',
        append=reader_js("""
            if (typeof global === 'undefined' || !global ||
                !Number.isFinite(global.gmlplayer_score) ||
                !Number.isFinite(global.gmlplayer_health)) return {state:'loading',value:0};
            if (!global.gmlplayer_score) return {state:'menu',value:0};
            return {state: global.gmlplayer_health <= 0 ? 'terminal' : 'playing',
                    value:global.gmlplayer_score};
        """),
    )
    off_line = Hook(
        OFF_LINE, '9a5bdb2ef5087c8f4d6561299d996147952642ac4634053018e41733282cce30',
        append=reader_js("""
            if (typeof g === 'undefined' || !g) return {state:'loading',value:0};
            const state = g.state === play ? 'playing' : g.state === end ? 'terminal' : 'menu';
            return {state, value:Math.floor(score / 10)};
        """),
    )
    readers = {game: Reader(game, (hook,), note='Unofficial local public-sample estimate')
               for game, hook in (('asteroid_capitalist', asteroid), ('blarglike', blarglike),
                                  ('off_line', off_line))}
    readers['cavebots'] = Reader(
        'cavebots', (), pins=((CAVEBOTS, 'f4b41f48dbe8b2b278db62e3baf2ef9cf39cf01282b35d2fddf9c1037243d21c'),),
        note='Unofficial local public-sample estimate from visible battle state',
    )
    return readers


@contextmanager
def register():
    from gga.browser import GameBrowser
    from gga.readers import READERS
    from gga.state import validate

    from .cavebots import BattleClock

    readers = build_readers()
    pause = ModuleType('gga.readers.pause')
    pause.without_pause = lambda reader: reader
    pause.pause_input_script = lambda game: None

    def wrap(method):
        async def read(browser):
            if browser.spec.id != 'cavebots':
                return await method(browser)
            if not hasattr(browser, '_local_battle_clock'):
                browser._local_battle_clock = BattleClock()
            clock = browser._local_battle_clock
            frame = browser.last_frame()
            return validate(clock.read(*frame) if frame is not None else {'state':'loading', 'value':0})
        return read

    with (patch.dict(READERS, readers, clear=True),
          patch.dict(sys.modules, {'gga.readers.pause': pause}),
          patch.object(GameBrowser, 'read', wrap(GameBrowser.read)),
          patch.object(GameBrowser, 'peek', wrap(GameBrowser.peek))):
        yield

# Local public-sample scoring (unofficial)

The public dataset ships the real sample games and local harness, but no
official game-state readers. This tool is for **local estimates only**, not
for a Kaggle notebook or submission. It supplies readers to the public
harness at runtime and leaves the dataset and agent unchanged. Nothing is
sent to Kaggle. The policy still receives the usual screenshot observations.

## Reproduce

Use the extracted public dataset on a machine with the agent requirements,
FastAPI and Uvicorn. Point Playwright at the bundled browser. On Linux,
ensure the headless Chromium and FFmpeg executables in the kit have the
execute bit set.

```sh
REPO="$(pwd)"   # repository root
DATA="$HOME/gga-data/data"
cd "$DATA"
unset GGA_MODEL_NAME GGA_MODEL_PORT GGA_SEED GGA_SEED_SALT
GGA_HEADLESS=1 PYTHONDONTWRITEBYTECODE=1 \
  PLAYWRIGHT_BROWSERS_PATH="$DATA/kit/browsers" PYTHONPATH="$REPO:$DATA" \
  python -m local_readers --games public --agent "$REPO/agent.py" \
  --out "$HOME/gga-data/local-reader-run"
```

This uses the same public default seed, one agent instance, and default
10-minute game-time budget as the unscored sweep. The local wall cap still
applies. The original runs recorded play video, timing, and actions but no
trusted score state. The local estimates require a new sweep with readers
enabled; they are not backfilled into the old logs.

## Metrics and limits

| Game | Local score source | Reference | Floor |
| --- | --- | ---: | ---: |
| Asteroid Capitalist | In-game dollars counter that drives the HUD and is incremented by the bounty event | 5760 | 0 |
| Blarglike | Displayed score counter updated by the game to floor number × nutrients | 902 | 1 |
| Cavebots | Whole virtual seconds in the longest continuously observed battle, identified by the battle's three bottom-bar resource labels | 600 | 0 |
| Off Line | Displayed gameplay counter, floor of the on-line tick counter divided by ten | 781 | 0 |

The browser readers use observed JavaScript state for three games;
Cavebots is a WebAssembly build and the reader uses the rendered battle HUD.
The Cavebots estimate can miss the start/end by the sampling interval and
does not identify a win or award its 600-point bonus. A recognized menu
without a battle yields zero survival; an unrecognized screen does not earn
time. The readers pin the inspected public build files and leave the original
browser controls and pause behavior intact.

The harness's `gga/scoring.py` and `games.json` supply
`clip((best raw - floor) / (reference - floor), 0, 1)` and the plain mean.
Do not infer a measured score from the harness aggregate alone: it substitutes
zero for missing readings. If the reader shows Asteroid Capitalist stayed in
the menu and its dollars counter was zero, report zero dollars earned
separately from the harness's raw best (null because menu readings do not
count). These readers do not reproduce the hidden evaluation builds and
their scoring implementation.

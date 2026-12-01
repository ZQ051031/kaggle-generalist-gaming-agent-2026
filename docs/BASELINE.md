# Fixed synthetic baseline

Measured the existing agent at `3fa3519ff862cab76e8d309ccc5ebe30b1b7b1e0`
without changing its policy, model, or harness. These are synthetic browser
scores, not Kaggle scores or a measurement against human players.

## Evaluation

- Three games, in order: **aim** (click targets), **catch** (move the paddle to
  catch balls), and **maze** (collect coins around a wall).
- Five episodes per game, 15 episodes per run, each lasting 20 logical seconds
  (400 frames, with a decision every four frames). Use the default logical
  clock without simulated model latency and disable the optional model.
- Base seeds: `23, 42, 71, 101, 137`. Each base seed starts a fresh browser
  and policy instance; the harness plays all three games in order with
  game seeds equal to the base seed plus the zero-based game index.
- Raw scores count targets hit, balls caught, or coins collected. Each
  episode's score is `clip((raw - floor) / (reference - floor), 0, 1)`.
  The floor is zero in all games. Synthetic reference rates were already
  defined in the harness: 4.00, 0.33, and 0.50 points/second for aim, catch,
  and maze, respectively (20-second references: 80, 6.6, and 10).
- Average the five normalized episode scores for each game, then take the
  unweighted mean of the three game means. Round only for display.

## Reproduce

Run from the repository root with Chrome for Testing available as
`google-chrome`. The two evaluation commands start separate Python processes.

```sh
python -m venv "$HOME/gga-baseline-venv"
source "$HOME/gga-baseline-venv/bin/activate"
python -m pip install -r requirements.txt
export GGA_CHROME="$(command -v google-chrome)"
unset GGA_MODEL_NAME GGA_MODEL_PORT
python measure_baseline.py
python measure_baseline.py
```

Measured on Ubuntu x86_64 with an Intel Xeon CPU (8 logical CPUs), Python
3.12.16, headless Chrome for Testing 156.0.8078.47, Playwright 1.60.0,
NumPy 2.5.5, and Pillow 13.0.0. `python -m pytest -q` reported
`14 passed in 2.75s` in the fresh environment; `python build_notebook.py --check`
reported `solution.ipynb matches the tracked sources`.

## Results

| Normalized score | Run 1 | Run 2 |
| --- | ---: | ---: |
| Aim | 1.000000 | 1.000000 |
| Catch | 0.981818 | 0.981818 |
| Maze | 0.800000 | 0.800000 |
| **Overall synthetic mean** | **0.927273** | **0.927273** |

Every episode's raw and normalized score matched between the two runs. The
raw scores and effective seeds were:

| Base seed | Aim seed / raw | Catch seed / raw | Maze seed / raw |
| ---: | ---: | ---: | ---: |
| 23 | 23 / 100 | 24 / 7 | 25 / 7 |
| 42 | 42 / 100 | 43 / 6 | 44 / 6 |
| 71 | 71 / 100 | 72 / 7 | 73 / 9 |
| 101 | 101 / 100 | 102 / 7 | 103 / 9 |
| 137 | 137 / 100 | 138 / 7 | 139 / 9 |

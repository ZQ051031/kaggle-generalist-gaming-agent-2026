from statistics import mean

from gaming_agent.mock import run


GAMES = ("aim", "catch", "maze")
SEEDS = (23, 42, 71, 101, 137)
SECONDS = 20


def main():
    scores = {game: [] for game in GAMES}
    print("Synthetic benchmark only (not a competition score)")
    for seed in SEEDS:
        results = run(seconds=SECONDS, seed=seed, simulated_latency=False, games=GAMES)
        for index, row in enumerate(results):
            game = row["game"]
            scores[game].append(row["normalized"])
            print(f"base_seed={seed} game={game} seed={seed + index} "
                  f"raw={row['raw']} normalized={row['normalized']:.6f}")
    game_means = {game: mean(values) for game, values in scores.items()}
    for game, score in game_means.items():
        print(f"{game} mean: {score:.6f}")
    print(f"Synthetic mean: {mean(game_means.values()):.6f}")


if __name__ == "__main__":
    main()

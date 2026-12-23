"""Compare three CPU models and check regression scores without downloading weights."""
import math

import tabcompass as tb


def main():
    species = tb.run_benchmark(
        tb.tab_dataset("iris"), "Species", "classification",
        models=["linear", "tree", "knn"], device="cpu", seed=42,
    )
    scores = species["scores"]
    print(scores[["model", "status", "accuracy", "brier"]].to_string(index=False))
    assert len(scores) == 3 and scores["accuracy"].between(0, 1).all()
    assert scores["brier"].map(math.isfinite).all()

    fuel = tb.run_benchmark(
        tb.tab_dataset("uci_9"), "mpg", "regression",
        models=["knn"], device="cpu", seed=42, evaluation="distribution",
    )
    print(fuel["scores"][["model", "status", "crps"]].to_string(index=False))
    assert len(fuel["scores"]) == 1 and math.isfinite(fuel["scores"]["crps"].iloc[0])


if __name__ == "__main__":
    main()

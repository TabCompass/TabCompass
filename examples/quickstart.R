# Compare the same data and CPU models as quickstart.py.
library(tabcompass)

species <- run_benchmark(
  tab_dataset("iris"), "Species", "classification",
  models = c("linear", "tree", "knn"), device = "cpu", seed = 42L
)
scores <- species$scores
print(scores[c("model", "status", "accuracy", "brier")])
stopifnot(nrow(scores) == 3L, all(scores$accuracy >= 0 & scores$accuracy <= 1),
          all(is.finite(scores$brier)))

fuel <- run_benchmark(
  tab_dataset("uci_9"), "mpg", "regression",
  models = "knn", device = "cpu", seed = 42L, evaluation = "distribution"
)
print(fuel$scores[c("model", "status", "crps")])
stopifnot(nrow(fuel$scores) == 1L, is.finite(fuel$scores$crps))

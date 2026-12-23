library(tabcompass)

if (nzchar(Sys.getenv("TABBENCH_WORKBENCH_PYTHON"))) {
  df <- tab_dataset("iris")
  ids <- c("linear", "tree")
  compare <- function(models, previous = NULL, seed = 42L) {
    run_benchmark(df, "Species", "classification", models, seed = seed,
                  stacking = "auto", ensemble = length(models) > 1L, tune = "auto",
                  previous_result = previous)
  }
  first <- compare(ids)
  snapshot <- first$reuse_state
  extended <- compare(c(ids, "knn"), first)
  stopifnot(is.character(snapshot), length(snapshot) == 1L, nzchar(snapshot),
            identical(first$reuse_state, snapshot),
            identical(extended$reuse$models, ids),
            extended$reuse$folds == 2L, extended$reuse$crossfits == 2L,
            all(extended$scores$status == "ok"),
            all(extended$scores$reused[extended$scores$model %in% ids]),
            !extended$scores$reused[extended$scores$model == "knn"],
            all(is.finite(extended$scores$brier)), all(is.finite(extended$scores$accuracy)),
            identical(first$test_rows, extended$test_rows))
  for (id in ids) {
    old <- subset(first$predictions, model == id)
    new <- subset(extended$predictions, model == id)
    stopifnot(identical(old$row_id, new$row_id), identical(old$predicted, new$predicted))
  }
  changed <- compare("linear", extended, 123L)
  stopifnot(length(changed$reuse$models) == 0L, !changed$scores$reused)
  bad <- try(compare("linear", list()), silent = TRUE)
  stopifnot(inherits(bad, "try-error"))
}

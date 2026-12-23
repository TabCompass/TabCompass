library(tabcompass)
catalog <- tab_datasets()
stopifnot(sum(catalog$access == "bundled") == 10L, !anyDuplicated(catalog$id),
          nrow(tab_datasets(TRUE)) == 73L, nrow(model_library()) == 42L, sum(model_library()$category == "foundation") == 19L)
stopifnot(!("tree_cover" %in% catalog$id), sum(tab_datasets(TRUE)$access == "external") == 63L)
# Only the package examples have all input columns preselected.
catalog <- subset(catalog, access == "bundled")
for (i in seq_len(nrow(catalog))) {
  d <- tab_dataset(catalog$id[i])
  stopifnot(identical(as.integer(dim(d)), as.integer(c(catalog$n[i], catalog$p[i] + 1L))),
            catalog$target[i] %in% names(d), nzchar(catalog$description_en[i]))
}

stopifnot(identical(eval(formals(run_benchmark)$models), c("linear", "tree", "knn")),
          !any(model_library()$weights_bundled))
# Package checks can run without Python. An explicit engine enables bridge tests.
if (nzchar(Sys.getenv("TABBENCH_WORKBENCH_PYTHON"))) {
  stopifnot(tabcompass_version()$engine$version == as.character(packageVersion("tabcompass")),
            tabcompass_doctor()$engine_available, tabcompass_doctor()$diagnostics$ok)
  overview <- model_plan("tabpfn", version = "3.5", device = "cpu")
  stopifnot(identical(overview$tasks$task, c("classification", "regression")),
            overview$shared_files == 1L, overview$files$size[[1]] > 0)
  prepared <- prepare_model("linear", device = "cpu")
  stopifnot(prepared$ready, identical(prepared$ready_tasks, c("classification", "regression")))
  inference <- run_tabcuq(context_size = 20L, bootstrap = 3L, repetitions = 2L)
  stopifnot(inference$scenario == "U1", nrow(inference$curve) == 20L, nrow(inference$first_context) == 20L,
            isTRUE(all.equal(inference$curve$truth, inference$curve$x)),
            all(inference$curve$coverage == inference$curve$covered_contexts / 2))
  intervals <- run_tabcuq(model = c("linear", "tree"), data = tab_dataset("uci_165"),
                          target = "Concrete compressive strength", context_size = 24L, query_rows = c(6L, 1L),
                          bootstrap = 3L, device = "cpu")
  stopifnot(intervals$succeeded == 2L, intervals$failed == 0L,
            identical(intervals$comparison$model, c("linear", "tree")),
            identical(names(intervals$results), c("linear@24", "tree@24")),
            all(vapply(intervals$results, function(x) identical(x$curve$row, c(6L, 1L)), logical(1))))
  # Optional integration test uses an already prepared regression adapter.
  adapter <- Sys.getenv("TABBENCH_TEST_CATALOG_UQ")
  if (nzchar(adapter)) {
    real <- run_tabcuq(model = c("kernel", adapter), data = tab_dataset("uci_165"),
                       target = "Concrete compressive strength", context_size = 72L, query_rows = c(6L, 3L),
                       bootstrap = 2L, timeout_seconds = 180)
    stopifnot(real$succeeded == 2L, identical(real$comparison$model, c("kernel", adapter)))
    for (item in real$results) {
      stopifnot(identical(item$curve$row, c(6L, 3L)), all(item$curve$lower <= item$curve$upper),
                all(is.finite(item$curve$lower)), all(is.finite(item$curve$upper)),
                !("coverage" %in% names(item$curve)))
    }
  }
  paper <- run_tabcuq(context_size = 12L, bootstrap = 3L, repetitions = 1L,
                      scenario = "U8", confidence = 0.90)
  stopifnot(identical(paper$scenario, "U8"), paper$nominal == .90, nrow(paper$curve) == 20L,
            isTRUE(all.equal(paper$curve$truth, paper$curve$x ^ 2)))
  run <- run_benchmark(tab_dataset("uci_560"), "Rented Bike Count", "regression",
                       models = c("linear", "tree"), split_mode = "extrapolation",
                       split_column = "hour_index", tail = "high")
  stopifnot(all(run$scores$status == "ok"), max(run$train_rows) < min(run$test_rows),
            run$recommendation$model %in% c("linear", "tree"))
  concrete <- run_benchmark(tab_dataset("uci_165"), "Concrete compressive strength", "regression",
                        models = c("kernel_svm", "tree", "linear"), seed = 42L,
                        primary_metric = "pearson_r2", device = "cpu")
  for (m in concrete$scores$model) {
    p <- concrete$predictions[concrete$predictions$model == m, ]
    expected <- stats::cor(as.numeric(p$actual), as.numeric(p$predicted))^2
    stopifnot(abs(concrete$scores$pearson_r2[concrete$scores$model == m] - expected) < 1e-10)
  }
  stopifnot(!("r_squared" %in% names(concrete$scores)),
            concrete$recommendation$metric == "pearson_r2", concrete$recommendation$direction == "max",
            abs(concrete$recommendation$value - max(concrete$scores$pearson_r2)) < 1e-10)
  fit <- run_benchmark(tab_dataset("iris"), "Species", "classification", models = "linear")
  stopifnot(is.finite(fit$scores$log_loss), nrow(fit$predictions) == length(fit$test_rows),
            fit$recommendations$point$metric == "accuracy", fit$recommendations$distribution$metric == "brier",
            sum(fit$calibration$linear$count) == length(fit$test_rows))
  for (id in c("iris", "uci_165")) {
    df <- tab_dataset(id)
    target <- names(df)[ncol(df)]
    task <- if (id == "iris") "classification" else "regression"
    metric <- if (id == "iris") "log_loss" else "pinball_p90"
    res <- run_benchmark(df, target, task, tune = "auto", stacking = "auto", primary_metric = metric)
    layer <- res$folds[[1L]]$stacking$stack_traditional
    stopifnot(all(res$scores$status == "ok"), length(layer$weights) == 3L,
              abs(sum(layer$weights) - 1) < 1e-8, identical(layer$min_weight, 1e-6),
              all(layer$weights >= layer$min_weight),
              res$recommendation$metric == metric)
    plan <- make_recipe(res, "stack_traditional")
    stopifnot(identical(plan$stacking$min_weight, layer$min_weight))
    fresh <- predict_new_data(df[res$train_rows, ], df[res$test_rows, ], target, task, recipe = plan)
    expected <- res$predictions$predicted[res$predictions$model == "stack_traditional"]
    stopifnot(isTRUE(all.equal(fresh$predictions$prediction_stack_traditional, expected, tolerance = 1e-7)))
  }
}

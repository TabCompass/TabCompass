library(tabcompass)

if (nzchar(Sys.getenv("TABBENCH_WORKBENCH_PYTHON"))) {
  path <- tempfile(fileext = ".csv")
  write.csv(data.frame(id = 100L + 1:32, x = 1:32, y = 2 * (1:32)), path, row.names = FALSE)
  data <- read_tabcompass_table(path)
  unlink(path)
  check <- inspect_data(data)
  shift <- compare_data(data[1:16, ], data[17:32, ], "x")
  stopifnot(check$duplicates == 0L, shift$overlap == 0L, shift$changes$column == "x")
  run <- run_benchmark(data, "y", "regression", models = "linear",
                       split_mode = "kfold", n_splits = 2L,
                       primary_metric = "mae", column_roles = c(id = "id"))
  stopifnot(length(run$folds) == 2L, identical(run$feature_columns, "x"),
            run$recommendation$metric == "mae", run$scores$win_rate == 1)
  fold <- run$folds[[2L]]
  recipe <- make_recipe(run, "linear", fold = 2L)
  pred <- predict_new_data(data, data.frame(x = 50), "y", recipe = recipe)
  stopifnot(abs(pred$predictions$prediction_linear - 100) < 1e-6, pred$n_train == 32L)
  explain <- interpret_model(data, "y", "regression", recipe, fold$train_rows, fold$test_rows,
                             method = "dependence", feature = "x", sample_size = 10L)
  stopifnot(all(explain$sample_rows %in% fold$test_rows),
            isTRUE(all.equal(explain$pdp, as.numeric(colMeans(explain$ice)))))
}

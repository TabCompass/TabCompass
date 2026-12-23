library(tabcompass)

if (nzchar(Sys.getenv("TABBENCH_WORKBENCH_PYTHON"))) {
  path <- tempfile(fileext = ".csv")
  write.csv(data.frame(x = 0:119, y = 1:120), path, row.names = FALSE)
  data <- read_tabcompass_table(path, file_limit_mib = 256L, sample_rows = 40L, sample_seed = 0L)
  again <- read_tabcompass_table(path, sample_rows = 40L, sample_seed = 0L)
  unlink(path)
  stopifnot(identical(data, again), nrow(data) == 40L, !is.unsorted(data$x),
            all(as.integer(row.names(data)) == data$y))
  run <- run_benchmark(data, "y", "regression", models = "linear")
  stopifnot(length(run$test_rows) == 10L, all(run$predictions$row_id == run$predictions$actual),
            all(run$predictions$row_id %in% data$y))
  recipe <- make_recipe(run, "linear")
  info <- interpret_model(data, "y", "regression", recipe, run$train_rows, run$test_rows,
                          repeats = 1L)
  stopifnot(setequal(info$sample_rows, run$predictions$row_id))
}

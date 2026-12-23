library(tabcompass)

if (nzchar(Sys.getenv("TABBENCH_WORKBENCH_PYTHON"))) {
  path <- tempfile(fileext = ".csv")
  write.csv(datasets::mtcars, path, row.names = FALSE)
  cars <- read_tabcompass_table(path, sample_rows = 24L, sample_seed = 0L)
  unlink(path)
  ids <- as.integer(row.names(cars))
  cars$cyl <- factor(cars$cyl)

  check_intervals <- function(out, n) {
    x <- out$curve
    stopifnot(identical(out$scenario, "real"), identical(out$target, "mpg"),
              identical(out$query_size, n), identical(out$repetitions, 1L),
              is.data.frame(x), nrow(x) == n, setequal(names(x), c("row", "lower", "upper")),
              !anyDuplicated(x$row), all(x$row %in% ids), all(is.finite(x$lower)),
              all(is.finite(x$upper)), all(x$lower <= x$upper),
              !any(grepl("coverage|width", names(out))))
  }

  single <- run_tabcuq(data = cars, target = "mpg", features = "wt",
                       context_size = 20L, bootstrap = 3L, query_size = 8L)
  check_intervals(single, 4L)
  selected <- ids[c(9, 2, 15)]
  cars_missing <- cars
  cars_missing$mpg[c(9, 2, 15)] <- NA_real_
  requested <- run_tabcuq(data = cars_missing, target = "mpg", features = "wt",
                          context_size = 21L, bootstrap = 3L, query_rows = selected)
  check_intervals(requested, 3L)
  stopifnot(identical(requested$curve$row, selected))
  one <- run_tabcuq(data = cars, target = "mpg", features = "wt",
                    context_size = 20L, bootstrap = 3L, query_rows = ids[3])
  check_intervals(one, 1L)
  stopifnot(identical(one$curve$row, ids[3]))
  for (bad in list(c(2, 2), 1.5, NA, integer(0), 0L, 100L)) {
    test <- try(run_tabcuq(data = cars, target = "mpg", context_size = 8L,
                           bootstrap = 3L, query_rows = bad), silent = TRUE)
    stopifnot(inherits(test, "try-error"))
  }
  grid <- run_tabcuq(data = cars, target = "mpg", features = c("wt", "cyl"),
                     context_size = c(10L, 16L), bootstrap = 3L, query_size = 5L)
  small <- grid$results[["kernel@10"]]
  large <- grid$results[["kernel@16"]]
  check_intervals(small, 5L)
  check_intervals(large, 5L)
  stopifnot(identical(small$curve$row, large$curve$row),
            !any(grepl("coverage|width", c(names(grid), names(grid$comparison)))))
}

library(tabcompass)

if (nzchar(Sys.getenv("TABBENCH_WORKBENCH_PYTHON"))) {
  # The held-out rows are deliberately out of order, including missing outcomes.
  cars <- datasets::mtcars
  ids <- c(9L, 3L, 20L)
  real <- function(d) {
    run_split_conformal("linear", context_size = 10L, data = d, target = "mpg",
                        features = "wt", query_rows = ids, seed = 17L)
  }
  out <- real(cars)
  cars$mpg[ids] <- c(NA_real_, 1e8, -1e8)
  missing <- real(cars)
  x <- out$curve
  stopifnot(identical(out$method, "split_conformal"), identical(out$scenario, "real"),
            out$calibration_size == 19L, out$calibration_rank == 19L,
            identical(x$row, ids), isTRUE(all.equal(x, missing$curve)),
            setequal(names(x), c("row", "prediction", "lower", "upper")),
            all(is.finite(x$prediction)), all(x$lower <= x$prediction),
            all(x$upper >= x$prediction), out$observation_count == length(ids),
            out$covered_count == sum(x$lower <= mtcars$mpg[ids] & mtcars$mpg[ids] <= x$upper),
            out$empirical_coverage == out$covered_count / length(ids),
            missing$observation_count == 2L, missing$empirical_coverage == 0,
            max(abs((x$upper - x$lower) - 2*out$radius)) < 1e-9)
  blank <- cars
  blank$mpg[ids] <- NA_real_
  no_y <- real(blank)
  stopifnot(isTRUE(all.equal(x, no_y$curve)), no_y$observation_count == 0L,
            is.null(no_y$empirical_coverage))
  sim <- run_split_conformal("linear", context_size = 25L, calibration_size = 39L,
                             query_size = 8L, repetitions = 3L)
  stopifnot(sim$observation_count == 24L, sim$calibration_rank == 38L,
            abs(sim$empirical_coverage - sim$covered_count/24) < 1e-9,
            nrow(sim$curve) == 8L, !("bootstrap" %in% names(sim)),
            all(sim$curve$covered == with(sim$curve, lower <= actual & actual <= upper)))
  grid <- run_split_conformal(c("linear", "tree"), context_size = c(8L, 10L),
                              data = cars, target = "mpg", query_rows = ids)
  stopifnot(grid$succeeded == 4L, nrow(grid$comparison) == 4L,
            all(grid$comparison$observation_count == 2L), all(grid$comparison$empirical_coverage == 0),
            all(vapply(grid$results, function(m) identical(m$curve$row, ids), logical(1))))
  short <- try(run_split_conformal("linear", context_size = 20L, data = cars,
                                    target = "mpg", confidence = .99), silent = TRUE)
  stopifnot(inherits(short, "try-error"))
}

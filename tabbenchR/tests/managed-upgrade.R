library(tabbenchR)
# R CMD check must not create environments. A disposable integration test can
# opt in by providing the expected managed engine.
expected <- Sys.getenv("TABBENCH_TEST_SHARED_ENGINE")
if (nzchar(expected)) {
  chosen <- tabbenchR::setup_workbench()
  stopifnot(identical(normalizePath(chosen), normalizePath(expected)))
  version <- tabbenchR::tabbench_version()
  stopifnot(identical(version$engine$version, as.character(packageVersion("tabbenchR"))))
}

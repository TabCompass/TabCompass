library(tabcompass)
all_data <- tab_datasets(include_external = TRUE)
chess <- subset(all_data, id == "uci_22")
lymph <- subset(all_data, id == "uci_63")
stopifnot(nrow(chess) == 1L, chess$target == "class", chess$p == 36,
          nrow(lymph) == 1L, lymph$p == 18)
# Optional integration check. This test never downloads external files.
folder <- Sys.getenv("TABBENCH_UCI_TEST_DIR")
if (nzchar(folder)) {
  data <- read_tabcompass_table(file.path(folder, "22.csv"))
  stopifnot(nrow(data) == 3196L, ncol(data) == 37L,
            sum(data$class == "won") == 1669L, "wtoeg" %in% names(data))
  fit <- run_benchmark(data, "class", "classification", models = "tree")
  stopifnot(all(fit$scores$status == "ok"))
  kidney <- read_tabcompass_table(file.path(folder, "336.csv"))
  stopifnot(is.numeric(kidney$bgr), sum(kidney$class == "ckd") == 250L)
  power <- read_tabcompass_table(file.path(folder, "235.csv"), sample_rows = 1200L)
  stopifnot(is.numeric(power$Global_active_power), nrow(power) == 1200L)
}

# Preview and install use the same pinned registry as the CLI and browser.
model_plan <- function(model, task = c("both", "classification", "regression"),
                       device = "auto", version = NULL) {
  engine_call("model_plan", list(model = model, task = match.arg(task),
                                 device = device, version = version))
}

prepare_model <- function(model, task = c("both", "classification", "regression"),
                          device = "auto", version = NULL, weights_path = NULL) {
  if (!is.null(weights_path)) weights_path <- normalizePath(weights_path, mustWork = TRUE)
  result <- engine_call("prepare_model", list(model = model, task = match.arg(task),
                        device = device, version = version, weights_path = weights_path))
  if (!isTRUE(result$ready)) warning(result$message, call. = FALSE)
  result
}

tabcompass_version <- function() {
  list(package = as.character(utils::packageVersion("tabcompass")),
       engine = if (!is.null(engine_python(required = FALSE))) engine_call("release") else NULL)
}

tabcompass_doctor <- function() {
  state <- tabcompass_version()
  state$r_version <- R.version.string
  state$engine_available <- !is.null(state$engine)
  if (state$engine_available) state$diagnostics <- engine_call("diagnostics")
  if (!state$engine_available) state$next_step <- "Select a matching Python interpreter or run tabcompass::setup_workbench()."
  state
}

tabcompass_help <- function() utils::help("tabcompass", package = "tabcompass")

#' Check download endpoints using anonymous HEAD requests, without loading weights.
check_model_network <- function(model, task = c("both", "classification", "regression"),
                                device = "auto", version = NULL) {
  engine_call("check_model_network", list(model = model, task = match.arg(task),
                                          device = device, version = version))
}

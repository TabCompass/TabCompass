storage_home <- function() {
  home <- Sys.getenv("TABBENCH_HOME")
  if (nzchar(home)) return(path.expand(home))
  if (nzchar(Sys.getenv("TABBENCHR_CACHE_DIR"))) return("")
  path <- if (.Platform$OS.type == "windows") {
    file.path(Sys.getenv("LOCALAPPDATA"), "TabBench", "storage-home.txt")
  } else file.path(Sys.getenv("XDG_CONFIG_HOME", path.expand("~/.config")), "tabbench", "storage-home.txt")
  if (!file.exists(path)) return("")
  lines <- readLines(path, n = 1L, warn = FALSE, encoding = "UTF-8")
  if (length(lines)) lines[[1L]] else ""
}

venv_python <- function(dir) {
  file.path(dir, if (.Platform$OS.type == "windows") "Scripts/python.exe" else "bin/python")
}

quickstart_engines <- function() {
  home <- Sys.getenv("TABBENCH_LAUNCH_HOME")
  base <- storage_home()
  if (!nzchar(home) && nzchar(base)) home <- file.path(base, "quickstart")
  if (!nzchar(home)) home <- if (.Platform$OS.type == "windows") {
    file.path(Sys.getenv("LOCALAPPDATA"), "TabBench", "quickstart")
  } else if (identical(Sys.info()[["sysname"]], "Darwin")) {
    path.expand("~/Library/Application Support/TabBench/quickstart")
  } else file.path(Sys.getenv("XDG_DATA_HOME", path.expand("~/.local/share")), "tabbench", "quickstart")
  markers <- Sys.glob(file.path(home, "*", ".tabcompass-wheel"))
  if (!nzchar(Sys.getenv("TABBENCH_LAUNCH_HOME"))) {
    bases <- if (nzchar(base)) file.path(base, "engine") else tools::R_user_dir("tabbenchR", "cache")
    markers <- c(markers, Sys.glob(file.path(bases, "workbench-*", ".tabcompass-wheel")))
  }
  if (!length(markers)) return(character())
  folders <- dirname(markers)
  venv_python(folders[file.exists(file.path(folders, "pyvenv.cfg"))])
}

engine_python <- function(required = TRUE) {
  wheel <- system.file("python", "tabcompass-1.0.0-py3-none-any.whl", package = "tabcompass")
  local <- Sys.getenv("LOCALAPPDATA")
  deployed <- if (nzchar(local)) venv_python(file.path(local, "TabBench", "runtime", "Python"))
  candidates <- unique(c(Sys.getenv("TABBENCH_WORKBENCH_PYTHON"), 
                         quickstart_engines(),
                         venv_python(file.path(tools::R_user_dir("tabbenchR", "cache"), "workbench-1.0.0")),
                         deployed, unname(Sys.which(c("python3", "python")))))
  candidates <- candidates[nzchar(candidates) & file.exists(candidates)]
  candidates <- candidates[!grepl("WindowsApps[/\\\\]python", candidates, ignore.case = TRUE)]
  for (exe in candidates) {
    test <- tryCatch(processx::run(exe, c("-c",
      paste("from importlib.metadata import version; import sys, pathlib, importlib.util;",
            "spec = importlib.util.find_spec('tabcompass');",
            "pkg = pathlib.Path(spec.origin).parent if spec and spec.origin else None;",
            "project = pkg.parent.parent / 'pyproject.toml' if pkg and pkg.parent.name == 'src' else None;",
            # A checkout can contain stale generated egg-info from an older build.
            "matching = ('version = ' + chr(34) + '1.0.0' + chr(34) in project.read_text('utf8').splitlines()",
            "if project and project.is_file() else version('tabcompass') == '1.0.0');",
            "invalid = (not matching or not pkg or not (pkg / '_session.py').is_file()",
            "or 'run_split_conformal' not in (pkg / '__init__.py').read_text(encoding='utf-8')",
            "or not (pkg / '_managed.py').is_file()",
            "or not (pkg / '_shared_deps.py').is_file()",
            "or 'def verify_environment(' not in (pkg / '_shared_deps.py').read_text(encoding='utf-8')) ;",
            # Internal 1.0 kits share a version. Require matching application files.
            "import zipfile; bundle = zipfile.ZipFile(sys.argv[1]) if sys.argv[1] else None;",
            "sys.exit(1 if invalid or bundle and any((pkg.parent / n).read_bytes() != bundle.read(n)",
            "for n in bundle.namelist() if n.startswith('tabcompass/') and not n.endswith('/')) else 0)"), wheel),
      error_on_status = FALSE, timeout = 8000), error = function(e) NULL)
    if (!is.null(test) && test$status == 0L) return(exe)
  }
  if (required) stop("Run tabcompass::setup_workbench() to install the matching Python engine.", call. = FALSE)
  NULL
}

setup_python <- function(python = NULL) {
  # RStudio on macOS may inherit a PATH that includes only Apple's Python.
  # Check the interpreter itself before creating any virtual environment.
  versions <- paste0("python3.", c(12, 11, 13, 10))
  if (is.null(python)) {
    extra <- if (Sys.info()[["sysname"]] == "Darwin")
      c(file.path("/opt/homebrew/bin", versions), file.path("/usr/local/bin", versions))
    previous <- if (.Platform$OS.type == "windows" && nzchar(Sys.getenv("LOCALAPPDATA")))
      file.path(Sys.getenv("LOCALAPPDATA"), "TabBench", "runtime", "CPython", "python.exe")
    candidates <- unique(c(Sys.getenv("TABBENCHR_PYTHON"), quickstart_engines(), extra,
                           unname(Sys.which(c(versions, "python3", "python", "py"))), previous))
  } else {
    candidates <- unique(c(python, unname(Sys.which(python))))
  }
  candidates <- candidates[nzchar(candidates) & file.exists(candidates)]
  candidates <- candidates[!grepl("WindowsApps[/\\\\]python", candidates, ignore.case = TRUE)]
  probe <- paste("import sys, venv, struct, sysconfig",
                 "assert (3,10) <= sys.version_info[:2] <= (3,13)",
                 "assert sys.implementation.name == 'cpython' and struct.calcsize('P') == 8",
                 "assert not sysconfig.get_config_var('Py_GIL_DISABLED')",
                 "print(sys.executable)", sep = "\n")
  for (exe in candidates) {
    checks <- if (tolower(basename(exe)) %in% c("py", "py.exe")) c("-3.12", "-3.11", "-3.13", "-3.10") else ""
    for (flag in checks) {
      args <- c(if (nzchar(flag)) flag, "-I", "-c", probe)
      ans <- tryCatch(processx::run(exe, args, timeout = 8000, error_on_status = FALSE),
                      error = function(e) NULL)
      if (!is.null(ans) && ans$status == 0L && file.exists(trimws(ans$stdout))) return(trimws(ans$stdout))
    }
  }
  stop("Install 64-bit CPython 3.10-3.13 with pip and venv (3.12 recommended), or supply its path via setup_workbench(python=...).", call. = FALSE)
}

setup_workbench <- function(python = NULL) {
  ready <- engine_python(FALSE)
  if (!is.null(ready) && is.null(python)) return(invisible(ready))
  python <- setup_python(python)
  wheel <- system.file("python", "tabcompass-1.0.0-py3-none-any.whl", package = "tabcompass", mustWork = TRUE)
  # The starter and command-line setup import this same standard-library installer.
  # The packaged wheel is local. Do not fetch model weights or write experiment data.
  script <- paste("import sys; sys.path.insert(0,sys.argv[1]);",
                  "from tabcompass._managed import setup_from_r;",
                  "setup_from_r(sys.argv[1],sys.argv[2])")
  result <- processx::run(python, c("-I", "-X", "utf8", "-c", script, wheel, "1.0.0"),
                          echo = TRUE, encoding = "UTF-8")
  lines <- strsplit(trimws(result$stdout), "\\r?\\n")[[1L]]
  exe <- utils::tail(lines, 1L)
  if (!length(exe) || !file.exists(exe)) stop("No verified TabCompass engine returned.", call. = FALSE)
  invisible(exe)
}

engine_call <- function(action, args = list()) {
  folder <- tempfile("tabcompass-r-")
  dir.create(folder, mode = "0700")
  on.exit(unlink(folder, recursive = TRUE))
  input <- file.path(folder, "request.json")
  output <- file.path(folder, "result.json")
  jsonlite::write_json(args, input, dataframe = "columns", auto_unbox = TRUE,
                       digits = NA, na = "null", null = "null", factor = "string")
  cmd <- processx::run(engine_python(), c("-m", "tabcompass.rbridge", action, input, output),
                       error_on_status = FALSE, encoding = "UTF-8")
  if (cmd$status != 0L) stop(trimws(paste(cmd$stderr, cmd$stdout)), call. = FALSE)
  jsonlite::fromJSON(output)
}

run_benchmark <- function(data, target, task, models = c("linear", "tree", "knn"),
                          train_fraction = 0.75, seed = 42L, split_mode = "random",
                          split_column = NULL, tail = "high", timeout_seconds = 120,
                          device = "auto", model_options = NULL, tune = FALSE, ensemble = FALSE,
                          evaluation = "performance", column_roles = NULL, primary_metric = NULL,
                          n_splits = 5L, cutoff = NULL, stacking = FALSE, previous_result = NULL) {
  if (!is.data.frame(data) || anyDuplicated(names(data)) || any(!nzchar(names(data)))) {
    stop("Supply a data frame with unique, nonempty column names.")
  }
  if (!is.null(previous_result)) {
    if (!is.list(previous_result) || !is.character(previous_result$reuse_state) ||
        length(previous_result$reuse_state) != 1L || is.na(previous_result$reuse_state)) {
      stop("previous_result must be a result returned by run_benchmark with reuse data.")
    }
    previous_result <- previous_result$reuse_state
  }
  args <- as.list(environment())
  args$source_rows <- source_positions(data)
  args$models <- I(as.character(models))
  args$column_roles <- if (length(column_roles)) as.list(column_roles)
  out <- engine_call("run", args)
  if (!is.data.frame(out$predictions)) {
    out$predictions <- data.frame(model = character(), row_id = integer(), actual = character(),
                                  predicted = character(), stringsAsFactors = FALSE)
  }
  for (key in c("dropped_rows", "train_rows", "test_rows")) out[[key]] <- as.integer(out[[key]])
  out$folds <- unname(out$folds)
  out
}

source_positions <- function(data) {
  rows <- attr(data, "tabcompass_source_rows", exact = TRUE)
  if (is.null(rows)) return(NULL)
  index <- rows[row.names(data)]
  if (!anyNA(index)) I(unname(index)) else NULL
}

read_tabcompass_table <- function(path, sheet = NULL, file_limit_mib = 200L,
                                sample_rows = NULL, sample_seed = 42L) {
  out <- engine_call("read_table", list(path = normalizePath(path, mustWork = TRUE), sheet = sheet,
                                        file_limit_mib = file_limit_mib, sample_rows = sample_rows,
                                        sample_seed = sample_seed))
  data <- out$data
  if (length(out$source_rows)) {
    row.names(data) <- as.character(out$source_rows + 1L)
    positions <- as.integer(out$source_rows)
    names(positions) <- row.names(data)
    attr(data, "tabcompass_source_rows") <- positions
  }
  data
}

inspect_data <- function(frame) {
  if (!is.data.frame(frame) || !nrow(frame) || anyDuplicated(names(frame))) {
    stop("Supply a non-empty data frame with unique column names.")
  }
  engine_call("inspect_data", list(frame = frame))
}

compare_data <- function(train, test, features) {
  if (!is.data.frame(train) || !is.data.frame(test) || !nrow(train) || !nrow(test) ||
      !length(features) || !all(features %in% intersect(names(train), names(test)))) {
    stop("Choose feature names shared by both non-empty data frames.")
  }
  engine_call("compare_data", list(train = train, test = test, features = I(as.character(features))))
}

make_recipe <- function(result, model, fold = 1L, model_options = NULL) {
  if (length(fold) != 1L || !is.numeric(fold) || !is.finite(fold) ||
      fold != floor(fold) || fold < 1L || fold > length(result$folds)) {
    stop("Choose an existing evaluation fold.")
  }
  settings <- result[c("target", "task", "seed", "device", "timeout_seconds", "column_roles")]
  settings$seed <- result$folds[[fold]]$seed
  settings$feature_columns <- I(as.character(result$feature_columns))
  settings$scores <- result$folds[[fold]]$scores
  settings$stacking <- result$folds[[fold]]$stacking
  engine_call("recipe", list(result = settings, model = model, fold = as.integer(fold),
                             model_options = model_options))
}

recipe_payload <- function(recipe) {
  if (is.null(recipe)) return(NULL)
  recipe$models <- I(as.character(recipe$models))
  recipe$feature_columns <- I(as.character(recipe$feature_columns))
  if (!length(recipe$model_options)) recipe$model_options <- NULL
  recipe
}

interpret_model <- function(data, target, task, recipe, train_rows, test_rows, method = "permutation",
                            feature = NULL, class_label = NULL, sample_size = 64L,
                            repeats = 3L, grid_size = 9L) {
  args <- as.list(environment())
  args$source_rows <- source_positions(data)
  args$train_rows <- I(train_rows)
  args$test_rows <- I(test_rows)
  args$recipe <- recipe_payload(recipe)
  engine_call("interpret", args)
}

predict_new_data <- function(train, test, target, task = c("classification", "regression"),
                             models = "linear", device = "auto", seed = 42L,
                             timeout_seconds = 120, model_options = NULL, column_roles = NULL,
                             recipe = NULL, outputs = NULL, confidence = 0.95, calibration_size = NULL,
                             threshold = NULL, positive_class = NULL, context_size = NULL,
                             bootstrap = 20L, query_rows = NULL) {
  for (frame in list(train, test)) {
    if (!is.data.frame(frame) || anyDuplicated(names(frame)) || any(!nzchar(names(frame)))) {
      stop("Supply training and test data frames with unique, nonempty column names.")
    }
  }
  if (missing(task) && !is.null(recipe)) task <- recipe$task
  engine_call("predict", list(train = train, test = test, target = target, task = match.arg(task),
                              models = I(as.character(models)), device = device, seed = seed,
                              outputs = I(as.character(outputs)), confidence = confidence,
                              calibration_size = calibration_size, threshold = threshold,
                              positive_class = positive_class, context_size = context_size,
                              bootstrap = bootstrap, query_rows = query_rows,
                              timeout_seconds = timeout_seconds, model_options = model_options,
                              column_roles = if (length(column_roles)) as.list(column_roles),
                              recipe = recipe_payload(recipe)))
}

run_tabcuq <- function(model = "kernel", context_size = 50L, bootstrap = 20L,
                       repetitions = 5L, seed = 42L, device = "auto", timeout_seconds = 120,
                       scenario = "U1", confidence = 0.95, data = NULL,
                       target = NULL, features = NULL, query_size = 20L,
                       query_rows = NULL) {
  inference_request(as.list(environment()))
}

run_split_conformal <- function(model = "kernel", context_size = 50L, calibration_size = NULL,
                                repetitions = 5L, seed = 42L, device = "auto", timeout_seconds = 120,
                                scenario = "U1", confidence = 0.95, data = NULL,
                                target = NULL, features = NULL, query_size = 20L,
                                query_rows = NULL) {
  args <- as.list(environment())
  args$method <- "split_conformal"
  inference_request(args)
}

inference_request <- function(args) {
  data <- args$data
  features <- args$features
  target <- args$target
  query_rows <- args$query_rows
  if (!is.null(data)) {
    if (!is.data.frame(data) || !nrow(data) || anyDuplicated(names(data)) ||
        anyNA(names(data)) || any(!nzchar(names(data)))) {
      stop("Supply a non-empty data frame with unique, nonempty column names.")
    }
    if (!is.character(target) || length(target) != 1L || !target %in% names(data)) {
      stop("Choose one numeric target column by name.")
    }
    if (!is.null(features)) args$features <- I(as.character(features))
    if (!is.null(query_rows)) {
      if (!is.numeric(query_rows) || !is.null(dim(query_rows)) ||
          !length(query_rows) || length(query_rows) > 2000L ||
          any(!is.finite(query_rows) | query_rows < 1 | query_rows > .Machine$integer.max |
              query_rows != floor(query_rows)) || anyDuplicated(query_rows)) {
        stop("Select 1 to 2000 distinct positive integer row numbers.")
      }
      args$query_rows <- I(as.integer(query_rows))
    }
    args$source_rows <- source_positions(data)
    # jsonlite otherwise adds non-default row names as an extra predictor.
    row.names(args$data) <- NULL
  } else if (!is.null(target) || !is.null(features) || !is.null(query_rows)) {
    stop("Supply data when selecting a target, features or query rows.")
  }
  engine_call("inference", args)
}

foundation_status <- function(task = c("classification", "regression"), model = "tabicl", device = "auto") {
  engine_call("status", list(task = match.arg(task), model = model, device = device))
}

prepare_foundation <- function(task = c("classification", "regression"), python = NULL,
                               model = "tabicl", device = "auto") {
  engine_call("prepare", list(task = match.arg(task), python = python, model = model, device = device))
}

device_options <- function() engine_call("devices")

prepare_runtime <- function(device = "cpu", python = NULL) {
  engine_call("runtime", list(device = device, python = python))
}

model_cards <- function(lang = "en") engine_call("cards", list(lang = lang))

prepare_tabm <- function(device = "auto") engine_call("tabm", list(device = device))

prepare_catalog_model <- function(model, task = c("classification", "regression"),
                                  device = "auto", weights_path = NULL) {
  engine_call("prepare_catalog", list(model = model, task = match.arg(task),
                                      device = device, weights_path = weights_path))
}

model_storage <- function() engine_call("storage")

removal_plan <- function(model) engine_call("removal_plan", list(key = model))

remove_model <- function(plan) {
  if (!is.list(plan) || !is.character(plan$id) || length(plan$id) != 1L ||
      !is.character(plan$token) || length(plan$token) != 1L)
    stop("Review removal_plan(model) and pass the complete plan to remove_model().")
  engine_call("remove_model", list(key = plan$id, token = plan$token))
}

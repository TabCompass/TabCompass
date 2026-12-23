# Run this file from the extracted folder with R 4.1 or later.
# 在解压后的文件夹中用 R 4.1 或更高版本运行此文件。
local({
  if (getRversion() < "4.1") stop("Please use R 4.1 or later.")
  file <- "tabcompass_1.0.0.tar.gz"
  if (!file.exists(file)) {
    script <- grep("^--file=", commandArgs(), value = TRUE)
    if (length(script)) {
      path <- sub("^--file=", "", script[1L])
      # Unix Rscript encodes spaces in the --file argument.
      if (!file.exists(path)) path <- gsub("~+~", " ", path, fixed = TRUE)
      file <- file.path(dirname(path), file)
    }
  }
  if (!file.exists(file)) stop("Open the extracted folder and run source('Start R.R') there.")
  # Direct Rscript/source calls use the same lock and recovery path as the shortcuts.
  if (!identical(Sys.getenv("TABBENCH_R_MANAGED"), "1")) {
    launcher <- file.path(dirname(file), "start_tabcompass.py")
    # An R session already knows exactly which R to use, even outside PATH.
    start <- function() {
      win <- .Platform$OS.type == "windows"
      previous <- Sys.getenv("TABBENCH_RSCRIPT", unset = NA_character_)
      on.exit(if (is.na(previous)) Sys.unsetenv("TABBENCH_RSCRIPT") else
                Sys.setenv(TABBENCH_RSCRIPT = previous), add = TRUE)
      Sys.setenv(TABBENCH_RSCRIPT = file.path(R.home("bin"), if (win) "Rscript.exe" else "Rscript"))
      name <- if (win) "Start Windows.cmd" else if (Sys.info()[["sysname"]] == "Darwin")
        "Start macOS.command" else "Start Linux.sh"
      shortcut <- file.path(dirname(file), "..", name)
      args <- c("--r", vapply(commandArgs(trailingOnly = TRUE), shQuote, ""))
      if (basename(normalizePath(dirname(file))) == "packages" && file.exists(shortcut)) {
        if (win) return(system2(normalizePath(shortcut), args))
        return(system2("/bin/sh", c(shQuote(shortcut), args)))
      }
      paths <- Sys.which(c("python3.12", "python3.11", "python3.13", "python3.10", "python3", "python", "py"))
      paths <- paths[nzchar(paths)]
      if (nzchar(Sys.getenv("TABBENCH_PYTHON"))) paths <- c(custom = Sys.getenv("TABBENCH_PYTHON"), paths)
      if (!length(paths) || !file.exists(launcher)) stop("Use the R shortcut from the complete starter folder.")
      system2(paths[[1L]], c(if (names(paths)[1L] == "py") "-3", "-I", shQuote(launcher), args))
    }
    status <- start()
    if (status != 0L) stop("The local TabCompass launcher could not finish. See the message above.")
  } else {
  cache <- Sys.getenv("TABBENCH_LAUNCH_HOME")
  home <- Sys.getenv("TABBENCH_HOME")
  if (!nzchar(home) && !nzchar(cache) && !nzchar(Sys.getenv("TABBENCHR_CACHE_DIR"))) {
    path <- if (.Platform$OS.type == "windows") {
      file.path(Sys.getenv("LOCALAPPDATA"), "TabBench", "storage-home.txt")
    } else file.path(Sys.getenv("XDG_CONFIG_HOME", path.expand("~/.config")), "tabbench", "storage-home.txt")
    if (.Platform$OS.type == "windows" && !file.exists(path) && !nzchar(Sys.getenv("TABBENCH_WORKBENCH_PYTHON"))) {
      bootstrap <- file.path(dirname(file), "start_tabcompass.py")
      py <- Sys.which(c("py", "python"))
      py <- py[nzchar(py)]
      if (file.exists(bootstrap) && length(py)) {
        rc <- system2(py[[1L]], c(if (names(py)[1L] == "py") "-3", "-I", shQuote(bootstrap), "--init-storage"))
        if (rc != 0L) stop("Run the TabCompass starter or set TABBENCH_HOME to a private directory.")
      }
    }
    if (file.exists(path)) home <- readLines(path, n = 1L, warn = FALSE, encoding = "UTF-8")[[1L]]
  }
  if (!nzchar(cache)) cache <- if (nzchar(home)) file.path(path.expand(home), "engine") else
    tools::R_user_dir("tabbenchR", "cache")
  lib <- file.path(cache, "quickstart",
                   paste0("R-", R.version$major, ".", strsplit(R.version$minor, ".", fixed=TRUE)[[1L]][1L]),
                   R.version$platform)
  dir.create(lib, recursive = TRUE, showWarnings = FALSE, mode = "0700")
  if (!dir.exists(lib) || file.access(lib, 2L) != 0L) stop("TabCompass cannot write its private R library.")
  lib <- normalizePath(lib, winslash = "/")
  # Also isolate R CMD INSTALL and child R sessions. .Library contains R itself.
  Sys.setenv(R_LIBS = lib, R_LIBS_USER = lib, R_LIBS_SITE = lib)
  .libPaths(lib, include.site = FALSE)
  if (!identical(.libPaths()[[1L]], lib)) stop("Cannot activate the private TabCompass R library.")
  prepare <- function() {
    packages <- c("jsonlite", "processx", "shiny")
    # A private runtime already ships with matching Shiny dependencies.
    privateR <- identical(Sys.getenv("TABBENCH_PRIVATE_R"), "1")
    location <- if (privateR) .libPaths() else lib
    versions <- vapply(packages, function(p) {
      if (length(find.package(p, lib.loc = location, quiet = TRUE)))
        as.character(packageVersion(p, lib.loc = location)) else "0.0"
    }, "")
    missing <- packages[versions == "0.0" | (packages == "shiny" & package_version(unname(versions)) < "1.8")]
    # R always searches .Library. Some installations place third-party
    # packages there too. Resolve transitive dependencies into our library.
    external <- function() {
      if (privateR) return(character())
      owned <- installed.packages(lib.loc = lib, noCache = TRUE)
      base <- installed.packages(lib.loc = .Library)
      db <- rbind(owned, base[!rownames(base) %in% rownames(owned), , drop = FALSE])
      deps <- unique(unlist(tools::package_dependencies(packages, db = db, recursive = TRUE)))
      setdiff(deps, c(rownames(owned), rownames(base)[base[, "Priority"] %in% c("base", "recommended")]))
    }
    if (length(missing) || length(external())) {
      message("Preparing TabCompass's private R packages… / 正在准备 TabCompass 专用 R 依赖")
      options(timeout = max(300, getOption("timeout")))
      mirror <- "https://cloud.r-project.org"
      type <- .Platform$pkgType
      db <- available.packages(repos = mirror, type = type)
      deps <- unique(unlist(tools::package_dependencies(packages, db = db, recursive = TRUE)))
      want <- setdiff(intersect(deps, rownames(db)), rownames(installed.packages(lib.loc = lib)))
      install.packages(unique(c(missing, want)), lib = lib, repos = mirror, available = db, type = type)
    }
    if (length(external()) ||
        !all(vapply(packages, requireNamespace, logical(1), quietly = TRUE, lib.loc = location)) ||
        packageVersion("shiny", lib.loc = location) < "1.8")
      stop("Cannot prepare private R packages. Check CRAN access and R version. On Linux check the build tools and system libraries. Library: ", lib)
    target <- file.path(lib, "tabcompass")
    previous <- file.path(lib, ".tabcompass-previous")
    pending <- file.path(lib, ".tabcompass-pending")
    if (dir.exists(pending)) {
      if (dir.exists(target) && !file.rename(target, tempfile(".interrupted-", tmpdir = lib)))
        stop("Cannot restore the interrupted R upgrade. Close existing R sessions first.")
      if (!file.rename(pending, target)) stop("Cannot restore the interrupted R installation.")
    }
    marker <- file.path(target, ".tabcompass-archive")
    digest <- unname(tools::md5sum(file))
    if (file.exists(marker) && identical(readLines(marker, warn = FALSE), digest) &&
        as.character(packageVersion("tabcompass", lib.loc = lib)) == "1.0.0") return(invisible(NULL))
    if ("tabcompass" %in% loadedNamespaces()) stop("Restart R before updating TabCompass.")
    if (dir.exists(target) && packageVersion("tabcompass", lib.loc = lib) > "1.0.0")
      stop("A newer R package is installed. Use the newer launcher.")
    stage <- tempfile(".tabcompass-stage-", tmpdir = lib)
    if (!dir.create(stage)) stop("Cannot create the R staging directory.")
    on.exit(unlink(stage, recursive = TRUE), add = TRUE)
    install.packages(file, lib = stage, repos = NULL, type = "source")
    dest <- file.path(stage, "tabcompass")
    if (!file.exists(file.path(dest, "DESCRIPTION")) ||
        as.character(packageVersion("tabcompass", lib.loc = stage)) != "1.0.0")
      stop("R staging failed. The current installation is unchanged.")
    writeLines(digest, file.path(dest, ".tabcompass-archive"))
    if (dir.exists(previous)) {
      if (isTRUE(nzchar(Sys.readlink(previous), keepNA = TRUE)) || !file.exists(file.path(previous, "DESCRIPTION")) ||
          read.dcf(file.path(previous, "DESCRIPTION"), fields = "Package")[1L] != "tabcompass")
        stop("Unexpected backup directory. No files replaced.")
      unlink(previous, recursive = TRUE)
      if (dir.exists(previous)) stop("Cannot rotate the previous R application.")
    }
    if (dir.exists(target) && !file.rename(target, pending))
      stop("Close existing R sessions before upgrading. The previous R package is unchanged.")
    success <- FALSE
    on.exit({
      if (!success) {
        if (dir.exists(target)) file.rename(target, file.path(stage, "failed"))
        backup <- if (dir.exists(pending)) pending else previous
        if (dir.exists(backup) && !file.rename(backup, target))
          warning("Previous R application kept at ", backup)
      }
    }, add = TRUE, after = FALSE)
    if (!file.rename(dest, target)) stop("Could not activate the staged R application.")
    if (!requireNamespace("tabcompass", lib.loc = lib, quietly = TRUE) ||
        as.character(getNamespaceVersion("tabcompass")) != "1.0.0")
      stop("The R application could not load.")
    verified <- get("engine_python", envir = asNamespace("tabcompass"))()
    if (normalizePath(verified) != normalizePath(Sys.getenv("TABBENCH_WORKBENCH_PYTHON")))
      stop("The selected R engine does not match the prepared Python environment.")
    if (dir.exists(pending) && !file.rename(pending, previous)) stop("R backup could not be retained.")
    success <- TRUE
  }
  if (!identical(Sys.getenv("TABBENCH_R_PREPARED"), "1")) prepare()
  if (!requireNamespace("tabcompass", quietly = TRUE) ||
      as.character(getNamespaceVersion("tabcompass")) != "1.0.0")
    stop("Restart R in a clean session and run this script again.")
  if (!identical(Sys.getenv("TABBENCH_SETUP_ONLY"), "1")) {
    args <- commandArgs(trailingOnly = TRUE)
    idx <- match("--idle-timeout", args)
    timeout <- if (is.na(idx)) 300L else as.integer(args[idx + 1L])
    tabcompass::run_app(launch.browser = !("--no-browser" %in% args), idle_timeout = timeout)
  }
  }
})

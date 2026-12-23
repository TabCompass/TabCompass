#' Bundled examples are readable even when the local engine has not been installed.
dataset_directory <- function() {
  path <- system.file("extdata", "catalog.csv", package = "tabcompass", mustWork = TRUE)
  utils::read.csv(path, encoding = "UTF-8", stringsAsFactors = FALSE, na.strings = "")
}

tab_datasets <- function(include_external = FALSE) {
  d <- dataset_directory()
  d$cached <- d$can_download <- FALSE
  d$download_bytes <- 0
  d$doi <- ""
  d$download[d$access == "external"] <- NA_character_
  root <- storage_home()
  if (!nzchar(root)) root <- Sys.getenv("TABBENCHR_CACHE_DIR", tools::R_user_dir("tabbenchR", "cache"))
  if (include_external || dir.exists(file.path(root, "datasets-v1"))) {
    state <- tryCatch(engine_call("dataset_status"), error = function(e) NULL)
    if (!is.null(state) && setequal(state$id, d$id)) {
      for (field in setdiff(names(state), "id")) d[[field]] <- state[[field]][match(d$id, state$id)]
    }
  }
  d$available <- d$access == "bundled" | d$cached
  if (include_external) d else d[d$available, , drop = FALSE]
}

dataset_entry <- function(id) {
  if (!is.character(id) || length(id) != 1L || is.na(id)) stop("Choose one dataset ID.")
  catalog <- dataset_directory()
  row <- catalog[catalog$id == id, , drop = FALSE]
  if (nrow(row) != 1L) stop("Unknown dataset ID: ", id, call. = FALSE)
  row
}

download_dataset <- function(id) {
  invisible(engine_call("download_dataset", list(dataset_id = dataset_entry(id)$id)))
}

remove_dataset <- function(id) {
  invisible(engine_call("remove_dataset", list(dataset_id = dataset_entry(id)$id)))
}

tab_dataset <- function(id, sample_rows = NULL, sample_seed = 42L) {
  row <- dataset_entry(id)
  if (row$access == "external" || !is.null(sample_rows)) {
    out <- engine_call("tab_dataset", list(dataset_id = id, sample_rows = sample_rows, sample_seed = sample_seed))
    data <- out$data
    if (length(out$source_rows)) {
      row.names(data) <- as.character(out$source_rows + 1L)
      positions <- as.integer(out$source_rows)
      names(positions) <- row.names(data)
      attr(data, "tabcompass_source_rows") <- positions
    }
    return(data)
  }
  path <- system.file("extdata", paste0(id, ".csv"), package = "tabcompass", mustWork = TRUE)
  utils::read.csv(path, check.names = FALSE, stringsAsFactors = FALSE, encoding = "UTF-8")
}

model_library <- function() {
  path <- system.file("extdata", "model_library.json", package = "tabcompass", mustWork = TRUE)
  jsonlite::fromJSON(path)
}

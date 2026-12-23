# The embedded app follows its Shiny host. Standalone run_app also watches
# the Python engine and exits after the final page and job go away.
start_workbench_engine <- function(standalone, idle_timeout = 300L) {
  exe <- engine_python()
  log <- tempfile("tabcompass-web-", fileext = ".log")
  options <- if (standalone) c("--idle-timeout", as.character(as.integer(idle_timeout))) else
    c("--isolated", "--idle-timeout", "0")
  server <- processx::process$new(exe, c("-m", "tabcompass", "--edition", "R", "--port", "0",
                                         "--no-browser", options),
                                  stdout = log, stderr = "2>&1", cleanup_tree = TRUE, supervise = TRUE)
  cleanup <- function() {
    if (server$is_alive()) try(server$kill_tree(), silent = TRUE)
    unlink(log)
  }
  ready <- FALSE
  on.exit(if (!ready) cleanup())
  deadline <- Sys.time() + 60
  repeat {
    lines <- if (file.exists(log)) readLines(log, warn = FALSE) else character()
    info <- grep("^TabCompass R (reused )? +http://127[.]0[.]0[.]1:[0-9]+/", lines, value = TRUE)
    if (length(info)) {
      ready <- TRUE
      return(list(url = sub("^.* (http://127[.]0[.]0[.]1:[0-9]+/).*", "\\1", info[1L]),
                  reused = grepl(" reused ", info[1L], fixed = TRUE), alive = server$is_alive, cleanup = cleanup))
    }
    if (!server$is_alive() || Sys.time() > deadline)
      stop(paste(c("TabCompass Python engine startup failed.", lines), collapse = "\n"))
    Sys.sleep(0.1)
  }
}

tabcompass_app <- function() workbench_ui()

workbench_ui <- function(engine = NULL) {
  state <- new.env(parent = emptyenv())
  start <- function() {
    standalone <- !is.null(engine)
    active <- if (standalone) engine else start_workbench_engine(FALSE)
    state$url <- active$url
    shiny::onStop(active$cleanup)
    if (standalone) {
      monitor <- shiny::observe({
        shiny::invalidateLater(1000, session = NULL)
        if (!active$alive()) shiny::stopApp()
      })
      shiny::onStop(function() monitor$destroy())
    }
  }
  ui <- function(request) {
    url <- state$url
    query <- if (is.null(request$QUERY_STRING)) "" else request$QUERY_STRING
    params <- shiny::parseQueryString(query)
    options <- c(if (identical(params$evaluation, "inference")) "evaluation=inference",
                 if (is.character(params$lang) && length(params$lang) == 1L && params$lang %in% c("zh", "en"))
                   paste0("lang=", params$lang))
    if (length(options)) url <- paste0(url, "?", paste(options, collapse = "&"))
    if (is.character(params$section) && length(params$section) == 1L &&
        params$section %in% c("predict", "interpretation", "experiments", "library", "datasets", "models", "guide"))
      url <- paste0(url, "#", params$section)
    shiny::tags$html(shiny::tags$head(shiny::tags$title("TabCompass R"),
      shiny::tags$meta(name = "viewport", content = "width=device-width, initial-scale=1"),
      shiny::tags$style("html,body,iframe{margin:0;height:100%;width:100%;border:0;display:block}")),
      shiny::tags$body(shiny::tags$iframe(title = "TabCompass R", src = url)))
  }
  shiny::shinyApp(ui = ui, server = function(input, output, session) {}, onStart = start)
}

run_app <- function(..., host = "127.0.0.1", launch.browser = interactive(), idle_timeout = 300L) {
  if (!is.numeric(idle_timeout) || length(idle_timeout) != 1L || !is.finite(idle_timeout) ||
      idle_timeout < 0 || idle_timeout > .Machine$integer.max || idle_timeout != floor(idle_timeout))
    stop("idle_timeout must be a nonnegative whole number of seconds.")
  engine <- start_workbench_engine(TRUE, idle_timeout)
  on.exit(engine$cleanup())
  if (engine$reused) {
    message("TabCompass R  ", engine$url)
    if (is.function(launch.browser)) launch.browser(engine$url)
    else if (isTRUE(launch.browser)) utils::browseURL(engine$url)
    return(invisible(engine$url))
  }
  shiny::runApp(workbench_ui(engine), ..., host = host, launch.browser = launch.browser)
}

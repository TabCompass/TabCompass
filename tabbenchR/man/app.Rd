\name{run_app}
\alias{run_app}
\alias{tabcompass_app}
\title{Launch the local tabular model comparison app}
\usage{
tabcompass_app()

run_app(..., host = "127.0.0.1", launch.browser = interactive(), idle_timeout = 300L)
}
\arguments{
  \item{...}{Additional arguments to \code{shiny::runApp()}, such as \code{port}.}
  \item{idle_timeout}{Seconds without a page or active job before a standalone
  workbench exits. Set to 0 to serve until stopped. Repeat launches reuse the
  existing standalone R engine. Embedded apps follow their Shiny host.}
  \item{host}{Address on which to listen. The default binds to the local machine.}
  \item{launch.browser}{Whether to open the app in the default browser.}
}
\description{
Compare tabular models on a shared holdout set through a local Shiny interface.
The Shiny launcher starts the shared local workbench engine. Set up a new machine
with \code{setup_workbench()} first. Select a language, a built-in dataset or
uploaded table, and a target. Run random or extrapolation evaluations, compare
scores and predictions, and inspect the recommended model. The model library
and guide explain local weight preparation, import formats and compute devices.
}
\value{
\code{tabcompass_app()} returns a \code{shiny.appobj}. \code{run_app()} runs the
application until it is stopped and returns the result of \code{shiny::runApp()}.
}
\examples{
if (interactive()) {
  run_app()
}
}

\name{make_recipe}
\alias{make_recipe}
\title{Reuse an evaluated model configuration}
\usage{
make_recipe(result, model, fold = 1L, model_options = NULL)
}
\arguments{
\item{result}{An evaluation from \code{\link{run_benchmark}}.}
\item{model}{A successful model ID, including \code{"ensemble"} if evaluated.}
\item{fold}{One-based split number.}
\item{model_options}{Original named options, including any local checkpoint paths.}
}
\description{Captures the chosen split's feature roles, tuned depth, ensemble members,
linear stacking weights and quantile intercepts where applicable,
and settings for a new fit. Pass the recipe to \code{\link{predict_new_data}} or
\code{\link{interpret_model}}. Supply original options again for custom models.}
\value{A list of settings including the fitted stacking layer where applicable.
Training records and fitted base model objects are excluded.}
\examples{
\dontrun{
run <- run_benchmark(iris, "Species", "classification", "linear")
recipe <- make_recipe(run, "linear")
predict_new_data(iris, iris[1:3, 1:4], "Species", recipe = recipe)
}
}

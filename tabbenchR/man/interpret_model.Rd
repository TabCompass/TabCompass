\name{interpret_model}
\alias{interpret_model}
\title{Explain a model on held-out records}
\usage{
interpret_model(data, target, task, recipe, train_rows, test_rows, method = "permutation",
                feature = NULL, class_label = NULL, sample_size = 64L,
                repeats = 3L, grid_size = 9L)
}
\arguments{
\item{data}{Original data frame in the same row order as in the evaluation.}
\item{target}{Response column name.}
\item{task}{The original task, classification or regression.}
\item{recipe}{A configuration from \code{\link{make_recipe}}.}
\item{train_rows, test_rows}{Disjoint one-based row indices of the selected split.}
\item{method}{One of \code{"permutation"}, \code{"dependence"} or \code{"shap"}.}
\item{feature}{Feature name for partial dependence and ICE.}
\item{class_label}{Class to explain for dependence or SHAP, defaulting to the last sorted training class.}
\item{sample_size}{Maximum number of test records sampled, 1 to 128. Permutation needs at least two.}
\item{repeats}{Number of shuffles per feature, 1 to 10.}
\item{grid_size}{Maximum number of grid values, 3 to 15.}
}
\description{Refits on the chosen training split and inspects sampled test rows.
A batch of perturbations is capped at 10,000 rows. Interpret associations cautiously
when features are correlated.}
\value{A list with sampled row IDs and method-specific results. Permutation reports
increases in classification error or RMSE. Dependence gives the grid, partial
dependence averages and individual conditional expectation curves. Native XGBoost
Tree SHAP returns signed contributions and mean absolute importances by original
feature, using raw margins for classification.}
\examples{
\dontrun{
res <- run_benchmark(iris, "Species", "classification", "linear")
recipe <- make_recipe(res, "linear")
interpret_model(iris, "Species", "classification", recipe, res$train_rows, res$test_rows)
}
}

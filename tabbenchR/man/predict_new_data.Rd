\name{predict_new_data}
\alias{predict_new_data}
\title{Predict new rows using a separate training set}
\usage{
predict_new_data(train, test, target, task = c("classification", "regression"),
                 models = "linear", device = "auto", seed = 42L,
                 timeout_seconds = 120, model_options = NULL, column_roles = NULL,
                 recipe = NULL, outputs = NULL, confidence = 0.95, calibration_size = NULL,
                 threshold = NULL, positive_class = NULL, context_size = NULL,
                 bootstrap = 20L, query_rows = NULL)
}
\arguments{
  \item{train}{Training data frame with named predictors and at least two rows
  with observed targets. Classification requires 2 to 50 classes.}
  \item{test}{Test data frame with at least one row and the same predictor names
  in any order. Extra columns and any target column are copied to the output.}
  \item{target}{Name of the training target.}
  \item{task}{Classification or regression.}
  \item{models}{Character vector of supported model IDs.}
  \item{device}{One of \code{"auto"}, \code{"cpu"}, \code{"cuda"} or \code{"mps"} (supported Apple silicon models).}
  \item{seed}{Model random seed.}
  \item{timeout_seconds}{Time limit per model, in seconds.}
  \item{model_options}{Named list of per-model settings. A supported fine-tune uses
\code{weights_path} under its custom ID, for example \code{custom_tabicl}.
See \code{\link{run_benchmark}} for checkpoint requirements.}
  \item{column_roles}{Named list or character vector of column roles as in \code{\link{run_benchmark}}.}
  \item{recipe}{Optional settings returned by \code{\link{make_recipe}}. These determine
  the selected model or ensemble, feature order, parameters, seed, device and time limit.
  A stack refits all original members and preserves the chosen split's weights.
  Regression stacks return their median prediction.}
  \item{outputs}{Point predictions are always returned. For regression optionally request
  \code{"interval"} (split conformal), \code{"quantiles"} (native equal-tail bounds
  plus P10, P50 and P90)
  or \code{"mean_ci"} (TabCUQ). Classification supports \code{"probabilities"}
  and \code{"prediction_set"}. Use manual mode for calibration and TabCUQ.}
  \item{confidence}{Coverage target, central quantile level or pointwise confidence level.
  Values 0.90, 0.95 and 0.99 select P5 to P95, P2.5 to P97.5 and P0.5 to P99.5
  respectively for uncalibrated model quantiles.}
  \item{calibration_size}{Training rows held out for conformal intervals or sets.
  Defaults to 20 percent rounded up, with a minimum of 9, 19 or 99 rows respectively.}
  \item{threshold}{Optional binary cutoff between 0 and 1.}
  \item{positive_class}{Label selected when its probability reaches the threshold.
  Defaults to the last label in sorted order.}
  \item{context_size}{Training rows for TabCUQ, 5 to 2000. Defaults to at most 100.}
  \item{bootstrap}{Wild bootstrap draws for TabCUQ, 2 to 10000.}
  \item{query_rows}{One-based test rows for TabCUQ, maximum 2000. Defaults to the first 20.}
}
\description{Fits selected models on labeled training rows outside the optional calibration set.
Test outcomes are used only for diagnostics. Under exchangeability, split conformal targets marginal
coverage of new outcomes. TabCUQ estimates intervals for the conditional mean, whose coverage cannot
be evaluated from individual outcomes. Each test row retains its position.}
\value{A list containing \code{predictions} (the test rows with appended predictions and any available class probabilities), \code{models} (per-model status and output column), \code{n_train}, \code{n_test}, \code{omitted}, \code{columns}, \code{task}, and \code{target}.}
\examples{
\dontrun{
result <- predict_new_data(iris, iris[1:3, 1:4], "Species", models = "linear")
result$predictions
}
}

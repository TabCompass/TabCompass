\name{run_benchmark}
\alias{run_benchmark}
\title{Compare models on shared evaluation splits}
\usage{
run_benchmark(data, target, task, models = c("linear", "tree", "knn"),
              train_fraction = 0.75, seed = 42L, split_mode = "random",
              split_column = NULL, tail = "high", timeout_seconds = 120,
              device = "auto", model_options = NULL, tune = FALSE, ensemble = FALSE,
              evaluation = "performance", column_roles = NULL, primary_metric = NULL,
              n_splits = 5L, cutoff = NULL, stacking = FALSE, previous_result = NULL)
}
\arguments{
\item{data}{Input data frame with at least four usable rows, a target and
one or more predictors. Individual models may restrict the number of
training rows, encoded predictors or classes.}
\item{target}{Response column name.}
\item{task}{Classification or regression, in lowercase.}
\item{models}{One or more supported model IDs. Baselines include linear, tree, random_forest,
boosting, xgboost, catboost, mlp (a compact tabular residual network) and tabm. Use custom_fm
for a user-trained ONNX graph with embedded weights. Use custom_mlp for a
compatible exported NumPy weight file. See \code{model_cards()} for foundation models.}
\item{train_fraction}{Desired training fraction, strictly between zero and one.}
\item{seed}{Nonnegative integer seed.}
\item{split_mode}{Single holdout (\code{"random"} or \code{"extrapolation"}),
repeated holdout (\code{"repeated"}), cross-validation (\code{"kfold"} or
\code{"group_kfold"}) or expanding training windows (\code{"rolling"}).}
\item{split_column}{Numeric or date column to order for extrapolation and rolling
windows, or a group identifier for grouped cross-validation.}
\item{tail}{Test on the high or low tail of the selected predictor.}
\item{timeout_seconds}{Time limit in seconds per model and outer split, including startup, fit and prediction. Stacking gives the batch of inner predictions a separate limit of the same duration per member.}
\item{device}{One of auto, cpu, cuda or mps (supported Apple silicon models). Classical scikit-learn methods use CPU.}
\item{model_options}{Named list of per-model options. For custom_tabdpt supply a named
list with weights_path pointing to a compatible local safetensors checkpoint.
For other supported fine-tunes, prefix the base ID with \code{custom_}, for example
\code{model_options = list(custom_tabicl = list(weights_path = "tuned.safetensors"))}.
Prepare the matching original release and task first. Provide a complete tensor set
with matching names, shapes and types. For custom_fm, provide weights_path pointing
to a labeled ONNX file. See the workbench Guide for export requirements.}
\item{tune}{Use \code{TRUE} to choose depth 2, 4 or 6 for tree, random_forest,
extra_trees, boosting, xgboost or catboost within each training set. Use \code{"auto"}
to keep the default fit if validation is infeasible. Point-only trees use
MAE when the primary metric requires quantiles.}
\item{previous_result}{Optional earlier result from \code{run_benchmark}.
Specify all desired model IDs in \code{models}, including the existing ones.
The engine reuses matching successful held-out predictions and, when
available, inner out-of-fold predictions. Changed inputs or missing
records require new fits. Reusing results does not modify the earlier run.}
\item{stacking}{Use \code{"auto"} to compare distinct, eligible linear stacks.
Alternatively choose one or more of \code{c("traditional","foundation","all")}.
The last group includes neural networks. At least two distinct models are required.
The programmatic default is \code{FALSE}. The workbench uses automatic selection.}
\item{ensemble}{Include an equal-weight average of successful models' probabilities or predictions. Select at least two models.}
\item{evaluation}{The default \code{"performance"} reports point metrics together with Brier scores for
class probabilities or CRPS for predictive quantiles. A missing probabilistic score leaves point results usable.
The previous \code{"prediction"} and \code{"distribution"} settings are also supported. Distribution mode ranks classifiers by the
sum-over-classes Brier score and regressors by approximate CRPS on 199 predictive quantiles.
Supported regression adapters include tabicl, tabdpt, custom_tabdpt, kumo and knn.
Distribution ensembles average aligned probabilities or same-level quantiles.}
\item{column_roles}{Named list or character vector mapping column names to
\code{"feature"}, \code{"target"}, \code{"id"}, \code{"group"}, \code{"time"}
or \code{"ignore"}. Unspecified non-target columns default to features.
Only feature columns enter the model.}
\item{primary_metric}{Optional tuning, ranking and recommendation metric.
Use accuracy, balanced_accuracy, macro_f1, roc_auc, log_loss or brier for
classification, or rmse, mae, pearson_r2, crps, pinball_loss, pinball_p10,
pinball_p50, pinball_p90 or quantile_calibration_error for regression.
The \code{pearson_r2} metric is the squared Pearson correlation of test
observations and predictions. Higher values indicate a stronger linear
relationship in either direction (0 to 1). Compare RMSE or MAE for error size.
A constant vector gives an undefined value and the model is unranked on this
metric. Multiple splits use the mean of the individual squared correlations.}
\item{n_splits}{Number of folds, repetitions or windows, from 2 to 20.}
\item{cutoff}{Optional numeric boundary or date for extrapolation. Values at
the boundary belong to the test set.}
}
\description{Use the shared local engine to evaluate predictions and genuine class probabilities.
Preprocessing uses training rows. Ties in the ordering column stay together in extrapolation.
Stacking estimates weights summing to one using up to three inner folds.
Every included member has weight at least 0.000001. All test rows in a split
use the same weights. Legacy plans retain their original fitted weights.
Classification minimizes cross-entropy. Regression minimizes pinball loss over
199 levels using a shared weighted prediction and a separate intercept per level.
The median is the point prediction. Within a split, intervals at a fixed level
have constant width and need not attain nominal coverage.}
\value{
A list with scores, predictions, probabilities, one-based train_rows, test_rows,
dropped_rows, split metadata and a recommendation. These split indices refer to
the supplied data frame, even when it is a sample. The top-level indices describe
the first split. The \code{folds} list contains row indices, scores and fitted
\code{stacking} weights and intercepts for each split.
\code{reuse} reports which models were reused. The opaque \code{reuse_state}
stores bounded prediction records for a future comparison. It may contain
sensitive predictions and should be protected like the returned results.
Aggregated scores include means, sample standard deviations, ranks and win rates.
The \code{baseline} uses the training mean for RMSE, the training median for MAE
or the training majority for accuracy, evaluated on the same held-out rows.
There is no correlation baseline for a constant prediction.
When distribution scores are requested,
\code{calibration} contains per-model top-label confidence bins for classifiers and
\code{interval_coverage} contains empirical central-interval coverage for quantile regressors.
\code{recommendations$point} uses the chosen point metric, defaulting to accuracy or RMSE, and
\code{recommendations$distribution} by Brier score or CRPS when available.
The \code{recommendation} field uses the primary metric, which defaults to binary
ROC AUC, multiclass log loss or regression RMSE for standard evaluations.}
\examples{
\dontrun{
setup_workbench()
res <- run_benchmark(tab_dataset("co2"), "uptake", "regression",
                     c("linear","random_forest"), split_mode="extrapolation",
                     split_column="conc", tail="high")
res$recommendation
}
}

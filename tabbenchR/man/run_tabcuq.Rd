\name{run_tabcuq}
\alias{run_tabcuq}
\title{Estimate pointwise confidence intervals for the conditional mean}
\usage{
run_tabcuq(model = "kernel", context_size = 50L, bootstrap = 20L,
           repetitions = 5L, seed = 42L, device = "auto", timeout_seconds = 120,
           scenario = "U1", confidence = 0.95, data = NULL,
           target = NULL, features = NULL, query_size = 20L,
           query_rows = NULL)
}
\arguments{
\item{model}{One or more of kernel (Gaussian kernel regression), tabicl, tabdpt,
kumo, linear, logistic_ridge, lasso, elastic_net, tree, knn, random_forest,
extra_trees, boosting, kernel_svm, sklearn_mlp, xgboost, catboost, mlp, tabm,
or any regression-capable catalog adapter by its \code{workbench_id}.
Examples include \code{c("kernel", "lightgbm", "tabpfn_2_6")}. Set up each
optional model for regression before running it. Each repetition requires
\eqn{B + 6} calls. Interval coverage depends on the estimator and data.
EBM uses main effects, two outer bags and at most 300 rounds for each TabCUQ fit.}
\item{context_size}{One or more sample sizes per independent context, each an integer
from 5 to 2000. For example, \code{c(25L, 50L, 100L)}.}
\item{bootstrap}{Number of wild bootstrap perturbations per context, from 2 to 10000.}
\item{repetitions}{Number of independent simulated contexts for empirical coverage, from 1 to 10000.
With real data, each setting uses one context.}
\item{seed}{Integer seed from 0 to 2147483646 for sampling, folds and bootstrap draws.}
\item{device}{auto, cpu, cuda or mps (supported Apple silicon models).
Automatic selection retries recognized GPU failures once on CPU within the original time budget.
Classical estimators, including sklearn_mlp, use CPU.}
\item{timeout_seconds}{Positive wall-clock budget for each model and context size combination.}
\item{scenario}{Use \code{"U1"} for the workbench's linear demo. The R API also
accepts \code{"sine_mean"} (the original default) and \code{"U2"} through \code{"U8"}.
Supplying \code{data} automatically selects real-data inference.}
\item{confidence}{Nominal pointwise confidence level, one of 0.90, 0.95 and 0.99.}
\item{data}{Optional regression data frame with unique column names. Omit for simulation.}
\item{target}{Name of the numeric response column. Required with \code{data}.}
\item{features}{Names of predictor columns. By default all columns except the response
are used. Exclude identifiers and any information unavailable at prediction time.}
\item{query_size}{Requested number of held-out rows from \code{data}, from 1 to 2000.
The maximum available is the number of rows with valid responses minus the largest
context size. Leave at least one row available.}
\item{query_rows}{Optional vector of 1 to 2000 distinct positive integer row numbers.
When supplied, these rows replace random selection and \code{query_size} is ignored.
Number data rows starting at 1, excluding the header. For data sampled by
\code{read_tabcompass_table()}, select original row numbers present in the sample.
Selected rows may have missing responses. They are excluded from fitting and
returned in the requested order. The remaining labelled rows must accommodate
the largest context.}
}
\description{Applies TabCUQ Algorithm 1 with five-fold out-of-fold residuals and
Rademacher perturbations to estimate pointwise confidence intervals for the conditional
mean \eqn{E(Y \mid X = x)}{E(Y | X = x)}. These intervals describe uncertainty in the
mean response at given predictor values. Individual outcomes can vary around this mean.
Distinct combinations run sequentially. At a given context size, models share contexts,
folds and bootstrap signs for the same seed. For real data, all combinations use the
same held-out rows, separate from their contexts.}
\value{A list containing settings and interval results.
For real data, \code{curve} has three columns. The one-based \code{row} identifies
the query row, and \code{lower} and \code{upper} are the confidence limits.
Samples from \code{read_tabcompass_table()} retain their original data row numbers.
The true conditional mean is unknown, so empirical coverage is unavailable.

For simulation, the result includes the first context, first-context estimates and
pointwise intervals, coverage and mean width at each fixed query, and grid averages.
A single context gives one coverage indicator per query.

For multiple combinations, \code{comparison} contains one summary row per setting.
The named list \code{results} contains individual results or errors, accessible as
\code{out$results[["kernel@25"]]}.}
\examples{
\dontrun{
demo <- run_tabcuq(scenario = "U1", context_size = 50L)
demo$curve

out <- run_tabcuq(data = datasets::mtcars, target = "mpg",
                  features = c("wt", "hp"), context_size = c(15L, 25L),
                  query_size = 5L)
out$results[["kernel@25"]]$curve

chosen <- run_tabcuq(data = datasets::mtcars, target = "mpg",
                     features = c("wt", "hp"), context_size = 20L,
                     query_rows = c(5L, 2L, 8L:10L))
chosen$curve
}
}
\references{Shi, Liu and Guo. TabCUQ: Context-Uncertainty Quantification for Tabular
Foundation Models. \url{https://arxiv.org/abs/2610.39558}.}

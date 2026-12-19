\name{run_split_conformal}
\alias{run_split_conformal}
\title{Split conformal prediction intervals for individual numeric outcomes}
\usage{
run_split_conformal(model = "kernel", context_size = 50L, calibration_size = NULL,
                     repetitions = 5L, seed = 42L, device = "auto",
                     timeout_seconds = 120, scenario = "U1", confidence = 0.95,
                     data = NULL, target = NULL, features = NULL,
                     query_size = 20L, query_rows = NULL)
}
\arguments{
\item{model}{One or more local regression model IDs as in \code{\link{run_tabcuq}}.}
\item{context_size}{Training sizes from 5 to 2000, excluding calibration and query rows.}
\item{calibration_size}{Number of separate labelled calibration rows, at most 2000.
The default uses 100, reduced on small real datasets after reserving queries.
The minimum is 9, 19 or 99 for coverage of 0.90, 0.95 or 0.99.}
\item{repetitions}{Independent simulation repetitions. Real data use one split.}
\item{seed}{Integer random seed.}
\item{device}{One of \code{"auto"}, \code{"cpu"}, \code{"cuda"} or \code{"mps"}.}
\item{timeout_seconds}{Positive time limit per model and training size.}
\item{scenario}{Simulation from \code{\link{run_tabcuq}}. The default is the linear demonstration.}
\item{confidence}{Target marginal prediction coverage, 0.90, 0.95 or 0.99.}
\item{data}{Optional local data frame. Supplying data replaces the simulation.}
\item{target}{Name of the numeric response column when supplying data.}
\item{features}{Predictor column names. Defaults to every column except the target.}
\item{query_size}{Number of new outcomes per simulation or maximum random holdout size
on real data, from 1 to 2000.}
\item{query_rows}{Optional distinct one-based source row numbers in display order,
overriding \code{query_size}. These rows may have missing outcomes.}
}
\description{Fit a regression model and calibrate symmetric prediction intervals
on disjoint labelled rows. All model and training-size combinations share
the calibration and query samples.}
\details{With \eqn{m} calibration rows and nominal coverage \eqn{p}, use the
\eqn{\lceil(m+1)p\rceil}-th smallest absolute calibration residual as the radius.
Under exchangeability and a fixed predictor, coverage is marginal. It need not
hold at every feature value or on a handpicked subgroup. Choosing a model using
the same calibration outcomes can invalidate coverage. For confidence intervals
for conditional means use \code{\link{run_tabcuq}}.}
\value{A list with \code{curve} (row, prediction, lower and upper), \code{radius},
\code{calibration_rank} and \code{mean_width}. On real data, \code{observation_count}
counts held-out rows with observed outcomes and \code{covered_count} counts those
inside their prediction intervals, including endpoints. Their ratio is
\code{empirical_coverage}, or \code{NULL} if no held-out outcomes are known.
Held-out outcomes are used only after prediction. Simulations report coverage
across independent samples and show observations from the first sample.
Multiple settings return \code{comparison} and \code{results}.}
\examples{
\dontrun{
run_split_conformal("linear", context_size = 20L, data = mtcars,
                    target = "mpg", confidence = 0.90, query_rows = c(2L, 3L))
}
}

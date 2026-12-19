\name{tab_datasets}
\alias{tab_datasets}
\alias{tab_dataset}
\alias{download_dataset}
\alias{remove_dataset}
\alias{model_library}
\title{Explore the local dataset catalogue}
\description{Browse bilingual dataset and model directories, find official downloads and load local examples.}
\usage{
tab_datasets(include_external = FALSE)
tab_dataset(id, sample_rows = NULL, sample_seed = 42L)
download_dataset(id)
remove_dataset(id)
model_library()
}
\arguments{
  \item{include_external}{Include datasets not yet downloaded.}
  \item{sample_rows}{Optional number of rows to sample before evaluation.}
  \item{sample_seed}{Seed used for random sampling.}
  \item{id}{A dataset identifier from the \code{id} column of \code{tab_datasets()}.}
}
\value{
\code{model_library()} returns model descriptions, official sources, permitted file links
and matching workbench identifiers for the imported model directory. The
\code{category} field is one of \code{foundation}, \code{neural}, or
\code{traditional}. \code{weights_bundled} records whether an official
checkpoint is distributed with an entry. It is \code{FALSE} for every
entry in this release.
\code{tab_datasets()} returns the dataset ID, display title, task, suggested
target, domain, description, source URL, row count \code{n}, predictor count
\code{p}, number of missing cells, predictor types, fraction of categorical
predictors, and number of target classes. The class count is missing for
regression tasks. \code{tab_dataset()} returns the original observations with
the target included. The two cache operations return invisible TRUE upon success.
}
\details{
The ten bundled CSV examples are available in both interfaces. The full
directory also lists 63 CC BY 4.0 datasets from UCI. The local engine verifies
downloads and shares the cache with Python. Only reviewed releases can be
downloaded. Removal affects only the verified local copy. Neither listing nor
reading triggers downloads. See each source for citation requests and terms.
}
\seealso{\code{\link{run_benchmark}}}
\examples{
tab_datasets()[, c("id", "task", "target", "n", "p")]
head(tab_dataset("iris"))
\dontrun{
download_dataset("uci_1")
head(tab_dataset("uci_1"))
remove_dataset("uci_1")
}
}

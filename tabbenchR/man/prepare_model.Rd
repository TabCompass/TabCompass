\name{prepare_model}
\alias{model_plan}
\alias{check_model_network}
\alias{prepare_model}
\title{Preview or prepare all supported tasks for a model}
\description{
Preview a local installation plan without downloading anything. After
reviewing the terms, prepare one or both supported tasks using the
versions registered in this release. No model weights are bundled.
}
\usage{
model_plan(model, task = c("both", "classification", "regression"),
           device = "auto", version = NULL)

check_model_network(model, task = c("both", "classification", "regression"),
                    device = "auto", version = NULL)

prepare_model(model, task = c("both", "classification", "regression"),
              device = "auto", version = NULL, weights_path = NULL)
}
\arguments{
\item{model}{A model ID from \code{\link{model_library}} or the family alias \code{"tabpfn"}.}
\item{task}{Prepare all supported tasks by default, or a single named task.}
\item{device}{One of \code{"auto"}, \code{"cpu"}, \code{"cuda"} or \code{"mps"} (supported Apple silicon models).}
\item{version}{Optional TabPFN release string, for example \code{"3.5"}.}
\item{weights_path}{A folder of official files or a single file for one task or a shared checkpoint. Obtain any required access from the publisher first.}
}
\details{
\code{check_model_network} tests representative official endpoints using anonymous
HTTPS HEAD requests. It sends no dataset or credentials and does not follow
redirects. An endpoint response cannot guarantee account access or a full
transfer. Confirm the publisher's terms before obtaining a checkpoint.

All TabPFN releases and other local-import models require authorized files.
The installer checks imported files, prepares dependencies and verifies predictions offline.
Where possible, both tasks reuse the environment and any identical checkpoint.
Distinct task files are acquired separately. Dependencies and supporting files
are additional to the estimated checkpoint size. Already prepared tasks are
skipped unless a replacement file is supplied. A partial installation keeps
successful tasks and warns about failures. Retry only the missing task.
}
\value{
A list with per-task status. The plan also contains the source and terms,
file list, usage notes and estimated additional bytes. The network check
returns the host, status, HTTP response when available and elapsed milliseconds. Preparation returns \code{ready},
\code{ready_tasks}, \code{results} and a diagnostic message.
}
\examples{
\dontrun{
model_plan("tabicl")
check_model_network("tabicl")
prepare_model("tabicl")
prepare_model("tabpfn", version = "3.5", weights_path = "tabpfn-v3.5-20260909.safetensors")
}
}

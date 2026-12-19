\name{prepare_foundation}
\alias{foundation_status}
\alias{prepare_foundation}
\alias{setup_workbench}
\alias{device_options}
\alias{model_cards}
\alias{prepare_runtime}
\alias{prepare_tabm}
\alias{prepare_catalog_model}
\title{Set up and inspect the local model runtime}
\usage{
setup_workbench(python = NULL)

foundation_status(task = c("classification", "regression"), model = "tabicl", device = "auto")

prepare_foundation(task = c("classification", "regression"), python = NULL,
                   model = "tabicl", device = "auto")

device_options()

prepare_runtime(device = "cpu", python = NULL)

prepare_tabm(device = "auto")

prepare_catalog_model(model, task = c("classification", "regression"),
                      device = "auto", weights_path = NULL)

model_cards(lang = "en")
}
\arguments{
\item{task}{Classification or regression.}
\item{python}{Optional absolute path to a local Python 3.10--3.13 executable with pip and venv.}
\item{model}{Model ID. For catalog adapters use the workbench_id in \code{model_library()}, for example tabpfn_v2 or lightgbm.}
\item{weights_path}{Optional local path to the official file, or a directory containing all required files for this task. With NULL, preparation fetches the official weights.}
\item{device}{auto, cpu, cuda or mps (supported Apple silicon models).}
\item{lang}{en or zh.}
}
\description{Set up the Python evaluation engine from the wheel bundled in this R package.
For both tasks use \code{\link{prepare_model}}. The lower-level
\code{prepare_foundation} and \code{prepare_catalog_model} operate on one task.
No model checkpoints ship with the package. Model preparation downloads the
requested checkpoint and installs missing inference dependencies for the
selected device. Additional catalog adapters install their dependencies in a local environment and verify a fit and prediction offline before enabling evaluation.}
\value{Setup invisibly returns the engine executable. Foundation status and preparation return
readiness information. The device and model functions return tables or lists describing
available options, upstream sources and licensing.}
\examples{
\dontrun{
setup_workbench()
model_cards("en")
device_options()
prepare_foundation("classification", model="tabdpt", device="cpu")
}
}

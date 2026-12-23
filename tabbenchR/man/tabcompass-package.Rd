\name{tabcompass-package}
\alias{tabcompass-package}
\alias{tabcompass}
\alias{tabcompass_version}
\alias{tabcompass_doctor}
\alias{tabcompass_help}
\docType{package}
\title{Local evaluation and prediction with TabCompass}
\description{
Inspect the R and Python versions, check the local installation or open this
guide. These functions do not install models. Diagnostic paths are local to
your computer. Remove private information before sharing their output.
}
\usage{
tabcompass_help()

tabcompass_version()

tabcompass_doctor()
}
\details{
Start with \code{\link{tab_datasets}} and \code{\link{model_library}}.
Use \code{\link{setup_workbench}} to install the matching engine if necessary,
then \code{\link{run_app}} to open the local interface.
Use \code{\link{model_plan}} before \code{\link{prepare_model}} to review
required files and terms. For scripted analyses see
\code{\link{run_benchmark}}, \code{\link{predict_new_data}} and
\code{\link{run_tabcuq}}. This build is for internal evaluation.
}
\value{A help object, a list of version identifiers, or a list describing the local installation.}
\examples{
head(tab_datasets()[, c("id", "task", "target")])
\dontrun{
tabcompass_version()
tabcompass_doctor()
}
}

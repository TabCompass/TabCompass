\name{model_storage}
\alias{model_storage}
\alias{removal_plan}
\alias{remove_model}
\title{Review disk use and remove local model files}
\usage{
model_storage()
removal_plan(model)
remove_model(plan)
}
\arguments{
  \item{model}{An entry ID reported by \code{model_storage()}.}
  \item{plan}{An unmodified plan returned by \code{removal_plan(model)}.
  Passing the plan to \code{remove_model} confirms permanent removal.}
}
\description{
Reports TabCompass-managed model files, estimated space reclaimed and shared
dependencies. The local R and Python applications use the same cache. A model
entry covers both classification and regression. A runtime entry may affect
several models. Removal never targets external installations, uploaded
originals, custom weights or experiment history. Finish jobs first.
}
\value{
\code{model_storage} returns cache information and a table of entries.
\code{removal_plan} returns the affected paths, an estimate and a confirmation
token. \code{remove_model} returns the confirmed plan, or stops if it changed.
}
\examples{
\dontrun{
model_storage()
plan <- removal_plan("lightgbm")
print(plan)
# After reviewing the plan, remove_model(plan) would delete the listed files.
}
}

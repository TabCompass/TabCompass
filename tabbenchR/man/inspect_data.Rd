\name{inspect_data}
\alias{inspect_data}
\alias{compare_data}
\title{Inspect a table or compare training and test features}
\usage{
inspect_data(frame)

compare_data(train, test, features)
}
\arguments{
\item{frame}{A non-empty data frame.}
\item{train, test}{The training and test data frames.}
\item{features}{Character vector of names shared by both tables.}
}
\description{Checks data in the local workbench engine. Use flagged differences as
prompts for further inspection before deciding whether to change an evaluation.}
\value{The single-table inspection lists duplicate counts, missing and distinct
values, possible identifiers and matching columns. Comparison lists flagged
differences in means, category frequencies or missingness and the number of
test rows matching a training feature vector.}

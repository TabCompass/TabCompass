\name{read_tabcompass_table}
\alias{read_tabcompass_table}
\title{Read a local table with the workbench import settings}
\usage{
read_tabcompass_table(path, sheet = NULL, file_limit_mib = 200L,
                    sample_rows = NULL, sample_seed = 42L)
}
\arguments{
\item{path}{Path to a CSV, TSV, TXT, XLSX or JSON file.}
\item{sheet}{Optional Excel worksheet name.}
\item{file_limit_mib}{Maximum file size in MiB, an integer from 1 to 2048.
The default is 200. An additional limit applies to unpacked Excel data.}
\item{sample_rows}{Optional maximum number of rows to sample without replacement.
Use an integer from 4 to 2147483647. The default \code{NULL} reads every row.}
\item{sample_seed}{Random seed used to select rows, an integer from 0 to 2147483647.}
}
\description{Uses the evaluation file reader. The table must have at least
four data rows and two columns with unique, nonempty names. Sampling takes
place before splitting into training and test sets. It does not change the
file size limit.}
\value{A data frame in source order.}
\examples{
\dontrun{
data <- read_tabcompass_table("sales.csv", sample_rows = 5000L, sample_seed = 42L)
}
}

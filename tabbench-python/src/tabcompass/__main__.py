"""Keep numerical thread pools local to an owned workbench process."""
import os


def configure_process():
    import sys
    from ._storage_home import configure_owned_process
    args = sys.argv[1:]
    info_only = args and args[0] in ("--version", "version", "help")
    if not info_only and not any(arg in ("-h", "--help", "--set-home") or arg.startswith("--set-home=")
                                 for arg in args):
        configure_owned_process()
    # Must run before NumPy, pandas or SciPy initializes native thread pools.
    # Importing tabcompass from a notebook never calls this function.
    for key in ("OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "OMP_NUM_THREADS",
                "NUMEXPR_NUM_THREADS", "VECLIB_MAXIMUM_THREADS", "BLIS_NUM_THREADS"):
        os.environ[key] = "1"


def main():
    configure_process()
    from ._cli import main as cli
    return cli()


if __name__ == "__main__":
    raise SystemExit(main())

"""Entry point of the bench bundled in the wheel: ``python -m gatherelay._cooperation --cell C1``."""

import sys

from .gatherelay_py import run_cooperation

if __name__ == "__main__":
    run_cooperation(["cooperation", *sys.argv[1:]])

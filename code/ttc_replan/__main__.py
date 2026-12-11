"""Allow ``python -m ttc_replan`` as an alias for the experiment CLI."""

from __future__ import annotations

import multiprocessing as mp

from .experiment import main

if __name__ == "__main__":
    mp.freeze_support()
    raise SystemExit(main())

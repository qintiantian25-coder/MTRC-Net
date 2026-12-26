"""Standalone General-only AUX-Q formal training/evaluation entry point."""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from ipt_experiments.general_aux_q import main  # noqa: E402


if __name__ == "__main__":
    main()

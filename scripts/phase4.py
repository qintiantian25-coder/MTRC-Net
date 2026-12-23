#!/usr/bin/env python3
"""Run only the independent Exp10 lifecycle."""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from ipt_experiments.phase4 import main

if __name__ == "__main__":
    main()

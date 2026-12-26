#!/usr/bin/env python3
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from ipt_experiments.external_eval import main  # noqa: E402

if __name__ == "__main__":
    main()

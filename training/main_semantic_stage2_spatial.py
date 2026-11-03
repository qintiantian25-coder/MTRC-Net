import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import training.main_semantic_stage2 as base                              # noqa: E402
from models.stage2_spatial import (                        # noqa: E402
    MGAFNet_SemanticStage2_Spatial, build_from_cfg_spatial,
)


base.MGAFNet_SemanticStage2 = MGAFNet_SemanticStage2_Spatial
base.build_from_cfg = build_from_cfg_spatial


def main(argv=None):
    return base.main(argv)


if __name__ == '__main__':
    raise SystemExit(main())

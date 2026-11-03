import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import training.main_semantic_stage2 as base                                    # noqa: E402
from models.mtrc_net import (                              # noqa: E402
    MTRCNet, build_mtrc_net,
)
from training.main_semantic_stage2_mgtrc import get_dataset_mgtrc               # noqa: E402
from training.train_blockv1 import Trainer_BlockV1                              # noqa: E402

FORBIDDEN_IN_DEV = ('test_severity', 'Q06', 'Q12', 'Q18', 'Q30')


def install_patches():
    base.MGAFNet_SemanticStage2 = MTRCNet
    base.build_from_cfg = build_mtrc_net
    base.Trainer_SemanticStage2 = Trainer_BlockV1
    base.get_dataset = get_dataset_mgtrc


def check_no_severity_paths(cfg_path):

    txt = open(cfg_path, encoding='utf-8').read()
    hits = [k for k in FORBIDDEN_IN_DEV if k in txt]
    if hits:
        raise SystemExit(f'拒绝：配置 {cfg_path} 出现禁用关键字 {hits}'
                         f'（severity 测试集在训练期间禁止使用）')


def main(argv=None):
    argv = list(sys.argv if argv is None else argv)
    if '--config_path' in argv:
        check_no_severity_paths(argv[argv.index('--config_path') + 1])
    install_patches()
    print('[MTRC-Net] monkeypatch 生效：MGAFNet_SemanticStage2 / build_from_cfg / '
          'Trainer_SemanticStage2 / get_dataset')
    return base.main(argv)


if __name__ == '__main__':
    raise SystemExit(main())

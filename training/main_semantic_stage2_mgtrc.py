import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import common.data_blindpixel as _dbp                                    # noqa: E402
from torch.utils.data import DataLoader                                  # noqa: E402

import training.main_semantic_stage2 as base                             # noqa: E402
from common.data_blindpixel_cropaware import BlindPixelDatasetCropAware  # noqa: E402
from models.stage3_trcm import (                         # noqa: E402
    MTRCNetCore, build_mtrc_core, freeze_non_trcm,
    TRCM_TRAINABLE_TOP, TRCM_EXCLUDED,
)


class MTRCNetCoreFrozen(MTRCNetCore):


    def __init__(self, config):
        super().__init__(config)
        tr, fr = freeze_non_trcm(self)
        self._mgtrc_trainable = tr
        self._mgtrc_frozen_count = fr
        self._mtrc_trainable = tr
        self._mtrc_frozen_count = fr
        groups = sorted({n.split('.')[1] for n in tr if len(n.split('.')) > 1})
        n_par = sum(p.numel() for p in self.parameters() if p.requires_grad)
        n_head = sum(p.numel() for p in self.restoration_network.trcm_head.parameters())
        print(f'[*] MTRC-Net / TRCM freeze: 可训练顶层组 {len(groups)} 个 {groups}')
        print(f'    TRCM head 参数量 = {n_head:,}')
        print(f'    可训练张量 {len(tr)} 个 / {n_par:,} 参数；冻结张量 {fr} 个')
        print(f'    显式排除组 = {TRCM_EXCLUDED}（`r_conv` 的输出 KR 在本 forward 里不被消费）')


def get_dataset_mgtrc(config, type='train'):

    ds_cls = BlindPixelDatasetCropAware if type == 'train' else _dbp.BlindPixelDataset
    dataset = ds_cls(
        data_root=config.dataset_path,
        mode=type,
        num_seq=config.num_seq,
        patch_size=config.patch_size,
    )

    is_train = (type == 'train')
    num_workers = int(config.nThreads)
    pin_memory = bool(getattr(config, 'pin_memory', True))
    persistent_workers = bool(getattr(config, 'persistent_workers', True)) and (num_workers > 0)
    prefetch_factor = int(getattr(config, 'prefetch_factor', 2))

    loader_kwargs = dict(
        dataset=dataset,
        batch_size=config.batch_size if is_train else 1,
        shuffle=is_train,
        num_workers=num_workers,
        pin_memory=pin_memory,
        drop_last=is_train,
        persistent_workers=persistent_workers,
    )
    if num_workers > 0:
        loader_kwargs['prefetch_factor'] = prefetch_factor

    return DataLoader(**loader_kwargs)


def install_patches():
    base.MGAFNet_SemanticStage2 = MTRCNetCoreFrozen
    base.build_from_cfg = build_mtrc_core
    base.get_dataset = get_dataset_mgtrc


def main():
    install_patches()
    print('[MTRC-Net/TRCM] monkeypatch 生效：MGAFNet_SemanticStage2 / build_from_cfg / get_dataset')
    return base.main()


MGAFNet_MGTRC_Frozen = MTRCNetCoreFrozen
get_dataset_trcm = get_dataset_mgtrc


if __name__ == '__main__':
    raise SystemExit(main())

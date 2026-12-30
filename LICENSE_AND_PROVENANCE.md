# License and provenance (v2.0.0)

## Upstream license retained

- `LICENSE` retains the MIT License with `Copyright (c) 2024 KAIST-VICLab` for the upstream FMA-Net code.
- This repository builds upon FMA-Net (https://github.com/KAIST-VICLab/FMA-Net) and retains the upstream copyright notice and the acknowledgment in the README. The notice was not removed or replaced.
- No bundled `third_party/` source tree, external comparison-model source code, or third-party model weights are included in this package. Internal adapters for external comparison models (BasicVSR++, BPCNet, WBTSN, EDVR, BasicSR/MMEditing SPyNet) were removed from the public tree.

## MTRC-Net code license

- MTRC-Net-specific code additions in this repository are licensed under the MIT License:

  `Copyright (c) 2026 Tiantian Qin`

- This copyright notice applies only to MTRC-Net-specific additions and does not alter the copyright status of FMA-Net-derived code, which remains under the retained upstream notice. See `LICENSE`.

## Model weights license

- The final Block-v1 AUX-Q E10 checkpoint asset `mtrc_net_aux_q_e10_v2.0.0.pt` (SHA256 `10559b2c91bcad31e8824b9e31981c67302e5ddcb9a1e818398a8505bf5d778a`) is licensed under the MIT License:

  `Copyright (c) 2026 Tiantian Qin`

- Full license terms are in `WEIGHTS_LICENSE.md`. This license applies only to the final model weights released with MTRC-Net v2.0.0; it does not cover datasets, the unreleased General AUX-Q E18 checkpoint, or alter the authorship of the associated manuscript.

## Dataset licensing

- General and Block-v1 datasets (and any future real-infrared data) are not included in this package. Dataset release licensing and redistribution rights have not been asserted by this repository release and require separate confirmation before dataset publication.

## Third-party provenance

- FMA-Net-derived code remains under the retained upstream notice; no additional third-party code or weights are redistributed here.

## Attribution

Actual manuscript authors/citation (see README):
Tiantian Qin, Zifei Yu, Haixin Jiang, Dandan Li, Xin Chen, and Peng Rao.

Unnecessary personal contact details, author-side filesystem paths and internal logs are omitted from this public release. Actual authors remain credited in the README/citation; upstream copyright and license notices are retained. This file is a provenance record, not legal advice.

# License and provenance (v2.0.0)

## Upstream license retained

- `LICENSE` is the MIT License with `Copyright (c) 2024 KAIST-VICLab`.
- This repository builds upon FMA-Net (https://github.com/KAIST-VICLab/FMA-Net) and retains the upstream copyright notice and the acknowledgment in the README. The notice was not removed or replaced.
- No bundled `third_party/` source tree, external comparison-model source code, or third-party model weights are included in this package. Internal adapters for external comparison models (BasicVSR++, BPCNet, WBTSN, EDVR, BasicSR/MMEditing SPyNet) were removed from the public tree.

## Pending author confirmation

The following items are intentionally left for the authors to confirm before any public license declaration or release:

1. **New MTRC-Net code copyright subject** — whether to keep `LICENSE` as the retained FMA-Net MIT notice for the combined repository and/or add a `NOTICE` or additional copyright line for the MTRC-Net authors.
2. **Model-weight public release license** — no license has been asserted for the Block-v1 AUX-Q E10 checkpoint asset; confirm the license and attribution wording for the weight release.
3. **Dataset public release license** — General and Block-v1 datasets (and any future real-infrared data) are not included in this package; confirm their release license and redistribution rights before publishing them.
4. **Third-party provenance** — FMA-Net-derived code remains under the retained upstream notice; no additional third-party code/weights are redistributed here.

## Attribution

Actual manuscript authors/citation (see README):
Tiantian Qin, Zifei Yu, Haixin Jiang, Dandan Li, and Peng Rao.

Unnecessary personal contact details, author-side filesystem paths and internal logs are omitted from this public release. Actual authors remain credited in the README/citation; upstream copyright and license notices are retained. This file is a provenance record, not legal advice; final license wording rests with the authors.

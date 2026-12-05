# Third-party notices

## HARL

Upstream: https://github.com/PKU-MARL/HARL. Compact snapshot: `external/HARL/`.
The upstream MIT license (Copyright (c) 2026 PKU-MARL) was verified on
2026-12-01 at https://github.com/PKU-MARL/HARL/blob/main/LICENSE and via the
GitHub API. License blob: `31898db5efc609d71929edbb9ba0e636d9eca987`.
The license is restored at `external/HARL/LICENSE`; original `setup.py` also
declares MIT. The frozen implementation is not replaced with latest upstream.

The compact snapshot omits DexHands/LAG and prunes their registry imports.
Historical source locations/hashes are documented in `provenance/relocation.csv`
and `data/matched_order_smac27m/`; retain all nested notices.

## A2PO

Snapshot: `external/A2PO-ICLR2023-main/`. Its existing MIT license, Copyright
(c) 2022 A2PO contributors, is retained verbatim. The integration lives
separately in `rhappo/integrations/a2po_official/`.

Pure SMAC argument parsing is relocated to `onpolicy/smac_config.py`, with an
unchanged function body; the experiment logger is imported lazily. These
import-safety changes let configuration planning run without the simulator.
The runtime integration and dry-run CLI share one argument builder in
`rhappo/integrations/a2po_official/configuration.py`.

## External assets and publications

StarCraft II, SMAC, MuJoCo and Google Research Football binaries/assets are not
redistributed. Their own licenses and installation conditions apply.
Manuscript files are maintained separately. The top-level source-code MIT
license retains the third-party licenses listed here.
## GRF_MARL integration

The football loss overlay in `external/GRF_MARL_overlay/` derives from
[jidiai/GRF_MARL](https://github.com/jidiai/GRF_MARL), pinned to commit
`6cf67a509dc204f5f413adaa57619652580c80f1`. It retains the copyright of Digital
Brain Laboratory, Yan Song and He Jiang and the Apache License, Version 2.0.
The full upstream license is included beside the overlay. R-HAPPO integration
changes and canonical-import changes are marked in the modified file.


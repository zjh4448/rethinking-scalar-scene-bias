# Dataset audit

**Date:** 2026-12-30  
**Scope:** integrity and independence checks for the data used in the final paper. No model evaluation or model selection was performed.

## Checks run

1. Final v2 test split:
   - `data_generation\validate_dataset.py --config config_final_test_v2.yaml --splits test --check-brightness`
   - Result: 4 scene manifests checked, 10 views per scene, **0 errors**, validation passed.
2. Original train/val:
   - `data_generation\validate_dataset.py --config config.yaml --splits train val --check-brightness`
   - Result: 8 scene/split manifests checked, **0 errors**, validation passed.
3. Final v2 independence:
   - `data_generation\check_final_v2_independence.py`
   - Result: **0 seed collisions**, **0 duplicate cameras**, **0 duplicate lights**; independence check passed.

## File counts

- `dataset_final_v2/test`: 4 scenes × 10 views = 40 views.
- Each scene: 110 EXR files and 1 manifest.
- Total: **440 EXR files, 4 manifests**, approximately **1.06 GB**.
- Original train: 4 × 500 = 2,000 paired views.
- Original val: 4 × 100 = 400 paired views.

## Interpretation

- The final v2 split is structurally complete and independent of the original train/val split and the old final split in terms of camera/light signatures and seed schedules.
- The brightness and header validation passed; no near-black targets or bad EXR headers were reported.
- The audit does not evaluate model performance and does not change the final-v2 consumption rule: the split was used once for final reporting and must not be reused for tuning.

## Notes

- `dataset_final/test` remains audit-only and is not used for final reporting.
- The audit is an integrity check, not a replacement for the paper's experimental evaluation.

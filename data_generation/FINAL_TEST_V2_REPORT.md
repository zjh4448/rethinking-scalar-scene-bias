# Fresh final-test split v2 — generation and validation report

**Date:** 2026-12-28  
**Status:** generated, validated, and reserved. **No model has been evaluated on this split.**  
**Output:** `<project-root>\dataset_final_v2\test`

## Why this split exists

The earlier `dataset_final/test` split was found to have been used prematurely:
`output_n2n\final_eval\seed42\4spp` contains seed-42 metrics whose `data_root`
is `dataset_final/test`, and `output_n2n\final_eval\seed42\spp_sweep` contains a
partial Cornell 1/2/4/8 spp sweep on that same split. This contradicted the
handoff statement that the split was unused.

The user chose to generate a fresh final split. The old `dataset_final` is
retained for audit only and is no longer a valid final-report split.

## New split

- Config: `data_generation\config_final_test_v2.yaml`.
- Scenes: Cornell Box, Kitchen, Living Room, Bathroom.
- Views: 10 new views per scene (40 total).
- Resolution: 512×512.
- Test inputs: 1, 2, 4, 8, 16, 32, 64 spp.
- Ground truth: 4096 spp.
- AOVs: albedo, normal, depth.
- Camera/light randomization: unchanged from the project's data-generation
  protocol.
- New test seed families:

| Scene | Test seed |
|---|---:|
| Cornell Box | 1,600,000 |
| Kitchen | 2,600,000 |
| Living Room | 3,600,000 |
| Bathroom | 4,600,000 |

These are disjoint from the seed schedules used for the original dataset and
for the old final split.

## Generation

Command (run from the project root with the Mitsuba environment):

```powershell
<project-root>\venv\Scripts\python.exe `
  data_generation\generate_dataset.py `
  --config config_final_test_v2.yaml --splits test
```

The successful run took about 10 minutes 12 seconds (2026-12-28
06:55:59–07:06:11). One bathroom view required two camera-sampling attempts;
all other views generated on the first attempt.

## Output and validation

- 444 files: 440 EXR files and 4 manifests.
- 40 `ground_truth.exr` files (4096 spp).
- 11 files per view (7 spp inputs, 1 GT, 3 AOVs).
- Total size: about 1.058 GB.
- `validate_dataset.py --config config_final_test_v2.yaml --splits test
  --check-brightness`: **passed, 0 errors**; all EXR headers, resolutions,
  channel layouts, view counts, and brightness checks passed.
- `check_final_v2_independence.py`: **passed, 0 errors**; no seed collisions
  with old schedules, no duplicate camera or light signatures inside v2, and no
  exact duplicate camera/light signatures against the original dataset or the
  old final split. Result JSON: `data_generation\final_test_v2_independence.json`.

## Protection against accidental reuse of the old split

- `eval_final.py` and `run_final_eval.py` now default to
  `dataset_final_v2/test`.
- Both `eval_final.py` and `eval_external_baselines.py` refuse to evaluate the
  old `dataset_final/test` unless the explicit audit-only
  `--allow-old-final-test` flag is passed.
- New final-run outputs should use a separate output root such as
  `output_n2n\final_eval_v2`.

## Use rule

This split is reserved for the single final evaluation after the final method,
seeds 43/44, LOSO, external baselines, spp/baseline protocol, and G-buffer
upper-bound model/protocol are frozen. Do not tune, select, or preview it before
then. No model evaluation was performed on it during this generation step.

No commit or push was performed.

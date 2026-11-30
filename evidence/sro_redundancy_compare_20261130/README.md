# SRO redundancy comparison, 2026-11-30

Public artifacts of the short two-arm redundancy experiment described in
`PROBLEM_FINDING_EXPERIMENTS.md` (experiments 1 and 2) and `RUN_ON_3090.md`.

## Scope

- Study: TCGA BLCA, DSS label, `5fold_uni2h` fold 0, seed 3
- Patch budget 4096, batch size 8, width 256, 10 slot iterations, 8 slots per modality
- Epoch budget: 5 epochs per arm (short engineering run, not the full 35-epoch budget)
- Device: `cuda:0` (NVIDIA RTX 5090, CUDA 12.8, PyTorch 2.10.0+cu128)
- Scope label: `development validation` — single fold, single seed, short budget

Both arms share the same UNI2-h features, split, initial seed and patch sampling
rule. The SRO arm applies the read-overlap regularizer to all 10 slot reads on
both the pathology and the omics side, margin `0.90`, each side averaged over its
10 rounds and the two sides summed; each side's weight ramps to `0.10` at epoch 5.

## Files

| File | Content |
| --- | --- |
| `redundancy_comparison.json` | Side-by-side metrics, per-arm traces and the `SRO - No SRO` deltas |
| `no_sro_config.json`, `sro_config.json` | The exact configuration of each arm |
| `no_sro_summary.json`, `sro_summary.json` | Terminal summary emitted by each run |
| `receipts/no_sro_receipt.json`, `receipts/sro_receipt.json` | Full per-epoch run receipts, source hashes and split identity |

The run receipts embed the SHA-256 of every source file that produced them, so
this evidence can be tied back to a specific commit of the code.

## What was and was not published

Model checkpoints and the prepared patient cache are **not** published. The
checkpoints (about 620 MB per arm) and the 32 GB patient cache are excluded from
the repository by `.gitignore`; only the JSON receipts, the metric report, the
arm configurations and the run summaries are tracked. The receipts contain no
patient identifiers.

## Reading the numbers

`pathology_read_BC_round_10` and `omics_read_BC_round_10` are the last-round slot
read overlap; closer to 1 means the slots tend to read the same patches or
pathways. `*_slot_pair_cosine` is the mean pairwise cosine similarity of the final
slot vectors. `*_across_patient_std_rms` is how much the slots change across
patients; values close to zero suggest the slots have collapsed to near-constants.
`validation_C_index` and `validation_NLL` are the risk ranking and the survival
loss on the development validation split.

## Boundaries

This is a single fold, single seed, 5-epoch engineering comparison on a
development validation split. It is not a matched baseline, not a
multi-fold estimate, and not a patient efficacy claim. The direction of the
per-side effects is the observation of interest; confirming which side caused
which change requires the single-side arms described in
`PROBLEM_FINDING_EXPERIMENTS.md`.

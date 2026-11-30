# Reconstruction arm comparison, 2026-11-30

Two-arm comparison of the reconstruction objectives in `ReconstructedSlotSPE`:
the default three objectives against a comparison arm that keeps only the
WSI-to-omics reconstruction.

## Arms

| | Three reconstruction | Cross only |
| --- | --- | --- |
| `self_reconstruction` | `True` | `False` |
| Pathology self-reconstruction | yes | no |
| Omics self-reconstruction | yes | no |
| WSI-to-omics reconstruction | yes | yes |
| Model parameters | 32,698,128 | 31,757,584 |

The only difference between the arms is `self_reconstruction` (and the device:
`cuda:0` versus `cuda:1`, one arm per GPU). The prepared manifest SHA-256, the
split identity, the source code hashes, the train/validation counts and the
training-event quantile edges are identical across the two receipts.

## Protocol

- TCGA BLCA, DSS label, `5fold_uni2h` fold 0, seed 3
- 30 epochs, batch size 8, patch budget 4096, width 256, 10 iterations, 8 slots per modality
- Entry point: `scripts/run_reconstructed_slotspe.py`
- Selection score: `observed NLL + 0.5 x reconstructed NLL` on the development validation split

## Files

| File | Content |
| --- | --- |
| `reconstruction_arm_comparison.json` | Final-epoch metrics, the best selection score, and the complete per-epoch logs of both arms |
| `receipts/*_receipt.json` | Full run receipts, including source hashes and split identity |
| `manifest.json` | SHA-256 and size of every published file in this directory |

## Reading the numbers

The four validation views are the observed-RNA prediction, the simulated-missing
prediction produced from the WSI branch, the pathology-only prediction, and the
unattenuated reconstruction prediction before the missing gate is applied.
C-index measures risk ranking; NLL is the discrete hazard survival loss.

Model checkpoints are not published. The receipts contain no patient identifiers.

## Boundaries

Single fold, single seed, 30-epoch engineering comparison on a development
validation split. It is not a matched multi-fold estimate and not a patient
efficacy claim.

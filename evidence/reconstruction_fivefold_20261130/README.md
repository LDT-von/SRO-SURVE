# Five-fold three-reconstruction results, 2026-11-30

Five-fold BLCA DSS development validation of `ReconstructedSlotSPE` with all three
reconstruction objectives enabled (pathology self-reconstruction, omics
self-reconstruction and WSI-to-omics reconstruction).

## Protocol

- TCGA BLCA, DSS label, `5fold_uni2h` folds 0-4, seed 3
- 30 epochs per fold, batch size 8, patch budget 4096
- Width 256, 10 slot iterations, 8 slots per modality, temporal pooling
- 304 training and 76 validation patients per fold; 380 unique patients overall
- Entry point: `scripts/run_reconstructed_slotspe.py`
- Selection score: `observed NLL + 0.5 x reconstructed NLL` on the development validation split
- Main result features: UNI2-h

Fold 0 was trained against the fold-0-only prepared cache; folds 1-4 against the
five-fold prepared cache. The patient features are the same UNI2-h source in both
cases, so the prepared manifest SHA-256 differs between fold 0 and the other
folds. The per-fold manifest and split-identity hashes are recorded in
`fivefold_summary.json`.

## Two reporting bases

The best epoch is early in every fold (folds 0, 1, 2, 3, 4 selected epochs
4, 2, 6, 4, 2), and the validation NLL degrades over the remaining budget. The
summary therefore reports both bases:

- `primary_best_checkpoint` — each fold at its best checkpoint, selected by the
  selection score. This is the main result.
- `secondary_final_epoch_30` — every fold at epoch 30, a fixed-budget reference
  that shows the overfitting.

## Results at the best checkpoints

| View | C-index | NLL |
| --- | --- | --- |
| Observed RNA | 0.6726 +/- 0.0571 | 0.7839 +/- 0.1009 |
| Reconstructed (simulated missing) | 0.6127 +/- 0.0365 | 0.7872 +/- 0.0177 |
| Pathology only | 0.6248 +/- 0.0419 | 0.7734 +/- 0.0203 |
| Unattenuated reconstruction | 0.5882 +/- 0.0374 | 0.9196 +/- 0.0975 |

Selection score: 1.1775 +/- 0.1042.

## Results at epoch 30

| View | C-index | NLL |
| --- | --- | --- |
| Observed RNA | 0.5733 +/- 0.0640 | 1.5201 +/- 0.2657 |
| Reconstructed (simulated missing) | 0.5757 +/- 0.1100 | 1.2206 +/- 0.3056 |
| Pathology only | 0.5810 +/- 0.1037 | 1.1501 +/- 0.3130 |
| Unattenuated reconstruction | 0.5768 +/- 0.1118 | 1.6304 +/- 0.2628 |

Selection score: 2.1304 +/- 0.4129.

## Reading the numbers

The observed-RNA prediction is the best view at the best checkpoints, and the
simulated-missing reconstruction trails it by about 0.06 C-index. The
unattenuated reconstruction, which applies the WSI-derived pathway embeddings
without the learned missing gate, is the weakest view. At epoch 30 every view
collapses toward the same level and the validation NLL roughly doubles, which
is the overfitting signature.

## Files

| File | Content |
| --- | --- |
| `fivefold_summary.json` | Aggregated statistics for both reporting bases, the per-fold hashes and the complete per-epoch logs |
| `receipts/fold*_receipt.json` | Full run receipts, including source hashes and split identity |
| `manifest.json` | SHA-256 and size of every published file in this directory |

## Boundaries

Five folds of one study, one seed, one feature type, development validation
splits only. This is not a held-out test estimate and not a patient efficacy
claim. The comparison against a cross-reconstruction-only arm has been run on
fold 0 alone and is published separately under
`evidence/reconstruction_arms_20261130/`; the five-fold comparison against that
arm has not been run.

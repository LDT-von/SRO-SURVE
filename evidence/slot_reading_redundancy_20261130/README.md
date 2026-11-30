# Slot reading redundancy on the five-fold three-reconstruction runs, 2026-11-30

Replay of the published five-fold `ReconstructedSlotSPE` checkpoints on their own
validation splits. The purpose is to measure how much slot redundancy the
reported scores actually carry: the pathology reader reads patches, the omics
reader reads measured-RNA pathway embeddings, and each modality is measured
inside its own domain.

Inference only. No training was run and no checkpoint was modified.

## What was replayed

| Fold | Best checkpoint epoch | Epoch-30 checkpoint | Cache |
| --- | --- | --- | --- |
| 0 | 4 | 30 | `blca_f0_prepared` |
| 1 | 2 | 30 | `blca_5fold_prepared` |
| 2 | 6 | 30 | `blca_5fold_prepared` |
| 3 | 4 | 30 | `blca_5fold_prepared` |
| 4 | 2 | 30 | `blca_5fold_prepared` |

The per-fold `prepared_manifest_SHA256` recorded in each run receipt matches the
prepared manifest on disk, so every checkpoint is replayed against the cache it
was trained on.

## Replay consistency

Every replayed validation score equals the value recorded in the corresponding
run receipt, for all four prediction views and for both NLL and C-index, at a
tolerance of `1e-9`. All ten replays match; the check is re-run at publication
time and fails loudly on any difference.

The replayed scores are therefore the same numbers the five-fold summary
reports, which means the redundancy figures below describe the model that
produced the published scores.

## Reading overlap at the best checkpoints

`BC` is the Bhattacharyya coefficient between two slots' reading distributions,
averaged over slot pairs and patients. `BC >= 0.99` counts a pair as saturated.

| Fold | Pathology BC, round 1 -> 10 | Pathology saturated pairs at round 10 | Omics BC, round 1 -> 10 | Omics saturated pairs at round 10 |
| --- | --- | --- | --- | --- |
| 0 | 1.0000 -> 1.0000 | 100% | 0.9786 -> 0.7060 | 56.1% |
| 1 | 1.0000 -> 1.0000 | 100% | 0.9995 -> 1.0000 | 100% |
| 2 | 0.9050 -> 0.9550 | 40.1% | 0.9316 -> 0.9243 | 28.1% |
| 3 | 0.9995 -> 1.0000 | 100% | 0.9951 -> 0.9926 | 80.0% |
| 4 | 1.0000 -> 1.0000 | 100% | 0.9994 -> 1.0000 | 100% |

At the best checkpoints the pathology slots are saturated in four of the five
folds, at every one of the ten reading rounds, and no slot is isolated in any
fold: all eight slots are redundant with at least one partner. Fold 2 is the
only fold with partial pathology redundancy.

The collapse is not a single-patch failure. The pathology reader still places
mass over 3763-3963 of the 4096 budgeted patches, and the largest single patch
takes only 0.03-0.14% of the read mass. The eight slots read essentially the
whole patch set, with identical distributions.

The training receipts agree: the recorded SRO loss at the best checkpoints is
1.94-2.00, the value that corresponds to a fully overlapping reading.

## What epoch 30 changes

Overlap and vector similarity both improve by epoch 30, while validation
accuracy degrades.

| Metric | Best checkpoints | Epoch 30 |
| --- | --- | --- |
| Pathology mean pair BC, round 10 | 0.9550-1.0000 | 0.6761-0.9799 |
| Pathology saturated pair fraction, round 10 | 40.1%-100% | 19.5%-68.4% |
| Pathology mean pair slot-vector cosine | 0.9840-0.9972 | 0.7667-0.9294 |
| Pathology across-patient std RMS | 0.0767-0.2868 | 0.9596-2.0739 |
| Omics mean pair BC, round 10 | 0.7060-1.0000 | 0.3765-0.7478 |
| Omics saturated pair fraction, round 10 | 28.1%-100% | 0.7%-8.5% |
| Omics mean pair slot-vector cosine | 0.4457-0.9960 | 0.4116-0.5656 |
| Omics across-patient std RMS | 0.2118-1.0765 | 1.3785-3.9085 |
| Observed-RNA C-index | 0.6058-0.7409 | 0.5089-0.6593 |

The SRO objective is doing what it was asked to do: the recorded training SRO
loss falls from 1.94-2.00 at the best checkpoints to 0.38-0.92 at epoch 30,
read overlap falls, and the slot vectors spread out across patients instead of
collapsing to constants.

The cost is validation accuracy. Three of the five folds lose 0.13-0.23
C-index by epoch 30, and the validation NLL roughly doubles in every fold.

## The tension this exposes

The checkpoints that are used for reporting are the early ones, and those are
the most redundant ones. In four of the five folds the reported number comes
from a checkpoint in which all eight pathology slots read identically. The
epoch-30 checkpoints are markedly less redundant, and markedly worse.

Removing the redundancy and keeping the reported accuracy are not both
achieved by the current objective weighting. An early stopping rule that
selects on the selection score will keep picking the collapsed model, because
the collapsed model scores better.

## Files

| File | Content |
| --- | --- |
| `slot_reading_diagnostics.json` | Per-fold, per-round BC and saturation, slot-vector geometry, across-patient variation, the replay consistency checks and the read-coverage probe |
| `receipts/fold*_receipt.json` | The full run receipts the replay was checked against |
| `manifest.json` | SHA-256 and size of every published file in this directory |

## Reproducing

```
python -X utf8 -B scripts/verify_fivefold_artifacts.py
python -X utf8 -B scripts/replay_slot_reading_diagnostics.py \
    --folds 0 1 2 3 4 --device cuda:0 \
    --output local_evidence/fivefold_slot_reading_diagnostics.json
python -X utf8 -B scripts/probe_pathology_read_coverage.py \
    --folds 0 1 2 3 4 --device cuda:0 \
    --output local_evidence/fivefold_pathology_read_coverage.json
python -X utf8 -B scripts/publish_slot_reading_diagnostics.py
```

The checkpoints and the prepared patient caches are not in this repository, so
a full rerun needs the local `local_evidence/` artefacts.

## Boundaries

Five folds of one study, one seed, one feature type, development validation
splits only. A saturated reading distribution shows that two slots extract the
same information from the same inputs; it does not by itself establish that the
shared information is useless, and it does not measure whether a diverse model
would be more accurate. The accuracy comparison here is between two checkpoints
of the same run, not between two models.

See `evidence/reconstruction_fivefold_20261130/` for the five-fold scores this
replay reproduces.

# BLCA pathology slot routing, 16 arms, fold 0, 2026-11-30

The sixteen training arms of the BLCA DSS slot-routing experiment, run on fold 0
with seed 3 and UNI 1024-dimensional features. Every arm shares one patient
split, one feature cache and one initial shared parameter draw.

## Protocol

| Item | Value |
|---|---|
| Study / endpoint | BLCA / DSS (`survival_months_dss`) |
| Fold / seed | 0 / 3 |
| Feature encoder | UNI, 1024 dimensions |
| Patients | 304 train, 76 validation, 0 excluded |
| Training patches | at most 4096 per patient per epoch, drawn without replacement |
| Validation patches | every valid patch of every validation patient |
| Reconstruction | pathology self, omics self, and pathology-to-omics |
| Epochs | 30 per arm, all arms completed |
| Checkpoint selection | lowest `observed NLL + 0.5 * reconstructed NLL` on the development split, ties to the earlier epoch |

The feature cache was prepared for this run from the UNI `.pt` slides at
`/data/CPathPatchFeature/blca/uni/pt_files` with `encoding_dim` 1024, over the
existing `5fold_uni2h` fold 0 split. The prepared manifest SHA-256 and the
split identity SHA-256 are recorded in `slot_routing_summary.json`; every arm
receipt carries the same pair, and the suite runner refuses an arm whose split,
shared initialization, configuration or source code differs from the others.

## Main table

See `tables/main_table.md` for the full table, the epoch-30 table, the slot
replacement replay and the per-arm maxima over the 30 epochs.

Headline numbers at the selected checkpoint, sorted by full-modality C-index:

| Arm | Best epoch | Pathology-only C-index | Full-modality C-index | Round-10 BC >= 0.99 | Slot-vector mean cosine |
|---|---:|---:|---:|---:|---:|
| A2 | 2 | 0.5302 | 0.5990 | 1.0000 | 0.9957 |
| A0 | 2 | 0.5378 | 0.5973 | 1.0000 | 0.9978 |
| A1 | 2 | 0.5395 | 0.5964 | 1.0000 | 0.9979 |
| A3 | 2 | 0.5370 | 0.5990 | 0.9807 | 0.9980 |
| B6 | 3 | 0.5760 | 0.5828 | 1.0000 | 0.9976 |
| B8 | 3 | 0.5786 | 0.5837 | 0.0000 | 0.9970 |
| B0 | 1 | 0.5811 | 0.5803 | 1.0000 | 1.0000 |
| B1 | 3 | 0.5718 | 0.5726 | 1.0000 | 0.9976 |
| B4 | 3 | 0.5743 | 0.5752 | 1.0000 | 0.9974 |
| B9 | 3 | 0.5675 | 0.5752 | 0.0000 | 0.9971 |
| B2 | 3 | 0.5735 | 0.5684 | 0.0420 | 0.9977 |
| B3 | 3 | 0.5854 | 0.5684 | 0.0426 | 0.9978 |
| B7 | 3 | 0.5718 | 0.5675 | 1.0000 | 0.9977 |
| B10 | 3 | 0.5735 | 0.5718 | 0.0013 | 0.9969 |
| B11 | 1 | 0.5506 | 0.5548 | 0.0000 | 0.9931 |
| B5 | 3 | 0.5556 | 0.5616 | 1.0000 | 0.9975 |

## What the run shows

**The selected checkpoints are almost fully saturated.** Every arm except A3,
B2, B3, B8, B9, B10 and B11 has a round-10 saturated-pair fraction of 1.0000,
and the slot-vector mean cosine is 0.9931 to 1.0000 in every arm. The seven
exceptions reach low overlap through a mechanism other than learned reading
behaviour: B2 and B3 apply a fixed soft coverage mask, and B8 through B11 apply
a fixed prototype prior. Their reading overlap is low by construction, not
because the model learned to read differently.

**Reading overlap and accuracy do not move together.** The arms with the
lowest overlap, B8 (0.0000 saturated pairs) and B11, are the weakest arms on
the selected checkpoint, with full-modality C-index of 0.5837 and 0.5548
against 0.5973 for the A0 baseline. B3 has the highest pathology-only C-index
of any arm at 0.5854 while reading far less redundantly than A0, which is the
one arm whose reading is both diverse and accurate.

**The selected checkpoint is far from the arm's own best accuracy.** The
selection score picks epoch 1, 2 or 3 for all sixteen arms, while the
full-modality C-index peak arrives at epoch 4 for most arms. A0 is selected at
epoch 2 with a full-modality C-index of 0.5973 and reaches 0.6321 at epoch 4.
The maxima over the 30 epochs are listed in `tables/main_table.md` and in
`slot_routing_summary.json`; they are taken on the same validation split that
selects the reported checkpoint and are therefore optimistic upper bounds, not
reportable scores. They are published because the gap between the selected
checkpoint and the arm's peak is large enough to change the reading of the
table.

**Slot replacement barely moves the selected checkpoints.** Replacing all eight
slots with the patient's own slot mean in the A arms leaves the full-modality
C-index exactly unchanged at 0.0000 at the best checkpoint of every arm, moves
the pathology-only C-index by at most 0.0025, and changes the mean absolute
logit by 0.00039 to 0.00092. Replacing the seven local slots with the patient's
global slot in the B arms changes the full-modality C-index by -0.0348 to
+0.0051 at the best checkpoint, with mean absolute logit changes of up to 1.55.
At epoch 30 the same replacements move the full-modality C-index by -0.0799 to
+0.0178 and the mean absolute logit change rises to 0.72 to 3.77. The reported
checkpoints therefore barely depend on slot differences, and the epoch-30
checkpoints depend on them much more. B0 is the degenerate case of this
intervention: all eight of its slots already hold the global vector, so the
replacement is a no-op and every B0 delta is exactly zero, which is the
consistency check on the replay.

**B11's residual contributes nothing measurable.** Zeroing the explicit local
residual produces the same full-modality C-index delta as the global slot
replacement at both checkpoints, and the same mean absolute logit delta of
0.29 at the best checkpoint and 1.76 at epoch 30. The two interventions are
therefore numerically indistinguishable for B11, which means the additive
residual is not carrying any information the global slot does not already
supply.

**The global baseline is competitive.** B0, in which all eight slot positions
hold the same global vector, reaches a full-modality C-index of 0.5803 and a
pathology-only C-index of 0.5811, against 0.5973 and 0.5378 for the A0
baseline. The pathology-only score of the pure global baseline is the second
highest of any arm, behind only B3 at 0.5854. On this fold the local slots do
not demonstrate a reliable prognostic gain over a global mean.

## Boundaries

One fold, one seed, one study, one feature type, development validation splits
only. The validation split has 76 patients, so differences of a few thousandths
of C-index are inside the noise. The A arms and the B arms are not a
single-switch comparison: the B arms add a global slot position and their own
routing mechanism, so the clean paired contrasts are inside the B family, B1
against B0 for the global slot, B2 against B3 for the soft coverage mask, and
B8 against B0 and B1 for the prototype prior. The round-10 BC of the
prototype-prior arms reflects the prior, not a learned reading distribution.
Patient data, feature caches and checkpoints are not in this repository.

## Files

| File | Content |
|---|---|
| `tables/main_table.md` | Main table, epoch-30 table, slot replacement replay, per-arm maxima |
| `slot_routing_summary.json` | Every metric of every arm at both checkpoints, the full 30-epoch logs, the shared hashes and the preflight records |
| `receipts/*_receipt.json` | The sixteen training receipts |
| `manifest.json` | SHA-256 and size of every published file |

## Reproducing

```
python -X utf8 -B scripts/prepare_sro_surv.py \
    --clinical-csv <clinical>/blca.csv \
    --rna-csv <rna>/blca_rna_inter.csv \
    --signature-csv <signatures>/combine_signatures.csv \
    --split-csv <splits>/5fold_uni2h/blca/fold_0.csv \
    --feature-encoder uni --features-root <features>/blca/uni/pt_files \
    --prepare --output-root local_evidence/blca_uni_f0_prepared
python -X utf8 -B scripts/run_blca_slot_routing_suite.py run \
    --prepared-root local_evidence/blca_uni_f0_prepared \
    --suite-root local_evidence/blca_slot_routing_uni_f0 \
    --device cuda:0 --torch-threads 8
python -X utf8 -B scripts/run_blca_slot_routing_suite.py summarize \
    --prepared-root local_evidence/blca_uni_f0_prepared \
    --suite-root local_evidence/blca_slot_routing_uni_f0 \
    --device cuda:0 --torch-threads 8 \
    --output local_evidence/blca_slot_routing_uni_f0_summary.json
python -X utf8 -B scripts/publish_blca_slot_routing.py
```

The run requires a PyTorch build with CUDA 12.8 or newer for the RTX 5090
compute capability `sm_120`; the default interpreter in this checkout carries a
`cu124` build that cannot use these GPUs.

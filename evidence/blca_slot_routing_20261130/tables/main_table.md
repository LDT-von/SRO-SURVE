# BLCA DSS fold 0, seed 3, UNI 1024-d: 16-arm slot routing results

Scope: BLCA DSS, fold 0, seed 3, UNI 1024-dimensional features, one shared
patient split and one shared feature cache for all sixteen arms. Training draws
at most 4096 patches per patient per epoch without replacement; validation uses
every valid patch. Three reconstruction objectives are kept in every arm and
every arm runs the full 30 epochs. `best.pt` is selected by the lowest
development validation `observed NLL + 0.5 * reconstructed NLL`, ties broken
towards the earlier epoch.

## Main table

BC is the Bhattacharyya coefficient between two slots' reading distributions at
reading round 10, computed per patient over valid patches only and averaged over
the valid slot pairs of that patient. A pair is saturated at BC >= 0.99. For the
B arms the pairs are the seven local slots; the global slot is excluded.

| Arm | Method | Best epoch | Pathology-only C-index | Full-modality C-index | Round-10 BC >= 0.99 | Round-10 mean BC | Slot-vector mean cosine |
|---|---|---:|---:|---:|---:|---:|---:|
| A0 | original competitive pathology slots | 2 | 0.5378 | 0.5973 | 1.0000 | 1.0000 | 0.9978 |
| A1 | current SRO on both modalities | 2 | 0.5395 | 0.5964 | 1.0000 | 1.0000 | 0.9979 |
| A2 | slot representation de-duplication | 2 | 0.5302 | 0.5990 | 1.0000 | 1.0000 | 0.9957 |
| A3 | within-patient patch anchor prior | 2 | 0.5370 | 0.5990 | 0.9807 | 0.9976 | 0.9980 |
| B0 | global mean at all eight slot positions | 1 | 0.5811 | 0.5803 | 1.0000 | 1.0000 | 1.0000 |
| B1 | one global slot plus seven competitive slots | 3 | 0.5718 | 0.5726 | 1.0000 | 1.0000 | 0.9976 |
| B2 | global slot plus permuted random masks | 3 | 0.5735 | 0.5684 | 0.0420 | 0.9321 | 0.9977 |
| B3 | GENESIS-V2 soft coverage masks | 3 | 0.5854 | 0.5684 | 0.0426 | 0.9321 | 0.9978 |
| B4 | serial slot reading | 3 | 0.5743 | 0.5752 | 1.0000 | 1.0000 | 0.9974 |
| B5 | Houba serial reading with residual evidence | 3 | 0.5556 | 0.5616 | 1.0000 | 1.0000 | 0.9975 |
| B6 | Sinkhorn transport read weights | 3 | 0.5760 | 0.5828 | 1.0000 | 1.0000 | 0.9976 |
| B7 | MESH entropic transport read weights | 3 | 0.5718 | 0.5675 | 1.0000 | 1.0000 | 0.9977 |
| B8 | MMP morphological prototypes | 3 | 0.5786 | 0.5837 | 0.0000 | 0.1125 | 0.9970 |
| B9 | PIBD prototype matching with survival scores | 3 | 0.5675 | 0.5752 | 0.0000 | 0.1126 | 0.9971 |
| B10 | DP-VIB survival latent prototypes | 3 | 0.5735 | 0.5718 | 0.0013 | 0.1496 | 0.9969 |
| B11 | additive local slot residual readout | 1 | 0.5506 | 0.5548 | 0.0000 | 0.1125 | 0.9931 |

## Epoch-30 checkpoints

| Arm | Epoch | Pathology-only C-index | Full-modality C-index | Round-10 BC >= 0.99 | Round-10 mean BC | Slot-vector mean cosine |
|---|---:|---:|---:|---:|---:|---:|
| A0 | 30 | 0.5709 | 0.5387 | 0.7613 | 0.9893 | 0.9283 |
| A1 | 30 | 0.5743 | 0.5981 | 0.3172 | 0.7977 | 0.8219 |
| A2 | 30 | 0.6083 | 0.5854 | 0.7467 | 0.9909 | 0.8351 |
| A3 | 30 | 0.5828 | 0.5633 | 0.9037 | 0.9951 | 0.9566 |
| B0 | 30 | 0.5370 | 0.5327 | 1.0000 | 1.0000 | 1.0000 |
| B1 | 30 | 0.5480 | 0.5467 | 1.0000 | 1.0000 | 0.9980 |
| B2 | 30 | 0.5472 | 0.5404 | 0.0420 | 0.9321 | 0.9983 |
| B3 | 30 | 0.5990 | 0.5939 | 0.0439 | 0.9380 | 0.9971 |
| B4 | 30 | 0.5259 | 0.5353 | 1.0000 | 1.0000 | 0.9982 |
| B5 | 30 | 0.5455 | 0.5314 | 1.0000 | 1.0000 | 0.9984 |
| B6 | 30 | 0.6079 | 0.5735 | 1.0000 | 0.9999 | 0.9981 |
| B7 | 30 | 0.5455 | 0.5212 | 1.0000 | 0.9999 | 0.9984 |
| B8 | 30 | 0.5599 | 0.5157 | 0.0000 | 0.1130 | 0.9879 |
| B9 | 30 | 0.6134 | 0.5790 | 0.0000 | 0.1134 | 0.9889 |
| B10 | 30 | 0.5404 | 0.5327 | 0.0013 | 0.1545 | 0.9916 |
| B11 | 30 | 0.5824 | 0.5722 | 0.0000 | 0.1222 | 0.7766 |

## Slot replacement replay

Each checkpoint is replayed a second time with the slot vectors replaced before
they are consumed by the readout: the A arms replace all eight slots with the
patient's own slot mean, the B arms replace the seven local slots with the
patient's global slot, and B11 additionally zeroes its explicit residual. The
deltas below are the replayed value minus the original value, at the same
checkpoint, on the same validation split.

| Arm | Checkpoint | Replacement | Pathology-only C-index delta | Full-modality C-index delta | Full-modality mean abs logit delta |
|---|---|---|---:|---:|---:|
| A0 | best | mean | 0.0000 | 0.0000 | 0.000389 |
| A0 | last | mean | 0.0187 | 0.0178 | 0.724885 |
| A1 | best | mean | -0.0008 | 0.0000 | 0.000425 |
| A1 | last | mean | -0.0586 | -0.0646 | 1.297671 |
| A2 | best | mean | 0.0008 | 0.0000 | 0.000921 |
| A2 | last | mean | 0.0085 | -0.0008 | 0.098930 |
| A3 | best | mean | 0.0025 | 0.0000 | 0.000499 |
| A3 | last | mean | -0.0021 | -0.0085 | 0.134224 |
| B0 | best | global | 0.0000 | 0.0000 | 0.000000 |
| B0 | last | global | 0.0000 | 0.0000 | 0.000000 |
| B1 | best | global | -0.0255 | -0.0289 | 1.475830 |
| B1 | last | global | -0.0654 | -0.0658 | 2.863970 |
| B2 | best | global | -0.0170 | -0.0187 | 1.488107 |
| B2 | last | global | 0.0000 | 0.0068 | 2.993324 |
| B3 | best | global | -0.0085 | -0.0153 | 1.399885 |
| B3 | last | global | -0.0374 | -0.0450 | 2.988378 |
| B4 | best | global | -0.0221 | -0.0297 | 1.498929 |
| B4 | last | global | -0.0569 | -0.0799 | 2.977477 |
| B5 | best | global | -0.0340 | -0.0348 | 1.482937 |
| B5 | last | global | -0.0076 | -0.0336 | 3.118845 |
| B6 | best | global | -0.0195 | -0.0297 | 1.499799 |
| B6 | last | global | 0.0013 | -0.0025 | 3.502562 |
| B7 | best | global | -0.0212 | -0.0221 | 1.483108 |
| B7 | last | global | -0.0323 | -0.0191 | 3.007505 |
| B8 | best | global | 0.0059 | -0.0110 | 1.481540 |
| B8 | last | global | -0.0612 | -0.0484 | 3.079955 |
| B9 | best | global | 0.0161 | 0.0051 | 1.554312 |
| B9 | last | global | -0.0578 | -0.0191 | 3.774804 |
| B10 | best | global | -0.0034 | -0.0280 | 1.440571 |
| B10 | last | global | -0.0059 | -0.0348 | 3.570002 |
| B11 | best | global | 0.0051 | 0.0000 | 0.290722 |
| B11 | best | no_residual | 0.0051 | 0.0000 | 0.290722 |
| B11 | last | global | 0.0157 | -0.0013 | 1.763529 |
| B11 | last | no_residual | 0.0157 | -0.0013 | 1.763529 |

## Maximum over the 30 development epochs

The largest full-modality and pathology-only C-index reached at any of the 30
epochs. These are maxima taken on the same validation split that selects the
reported checkpoint, so they are optimistic upper bounds and are not reportable
scores. They are listed because the gap between them and the selected checkpoint
is large: the selection score picks epoch 1, 2 or 3 for every arm while the
C-index peak usually arrives at epoch 4.

| Arm | Peak full-modality C-index | Peak epoch | Peak pathology-only C-index | Peak epoch |
|---|---:|---:|---:|---:|
| A0 | 0.6321 | 4 | 0.6134 | 13 |
| A1 | 0.6423 | 4 | 0.6610 | 25 |
| A2 | 0.6585 | 6 | 0.6083 | 30 |
| A3 | 0.6729 | 6 | 0.6296 | 15 |
| B0 | 0.6389 | 4 | 0.6211 | 4 |
| B1 | 0.6270 | 4 | 0.6219 | 4 |
| B2 | 0.6228 | 4 | 0.6160 | 4 |
| B3 | 0.6202 | 4 | 0.6211 | 15 |
| B4 | 0.6347 | 8 | 0.6185 | 4 |
| B5 | 0.6313 | 9 | 0.6075 | 4 |
| B6 | 0.6287 | 4 | 0.6228 | 4 |
| B7 | 0.6389 | 4 | 0.6219 | 10 |
| B8 | 0.6117 | 4 | 0.6202 | 13 |
| B9 | 0.6364 | 4 | 0.6279 | 4 |
| B10 | 0.6219 | 4 | 0.6202 | 4 |
| B11 | 0.6168 | 4 | 0.6126 | 4 |

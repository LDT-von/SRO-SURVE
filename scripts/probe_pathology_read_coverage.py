"""Probe how many input tokens the pathology slots actually read.

A saturated BC can mean either "the slots read the same patches" or "the
slots read a single patch each". This probe reports the effective number of
patches carrying read mass, so the collapse mechanism is visible.
"""

import argparse
import json
import sys
from pathlib import Path

sys.dont_write_bytecode = True
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import torch

from research_models.common_private_synergy.patient_pilot_engine import PreparedStore
from research_models.sro_surv.engine import scaled_batch
from research_models.sro_surv.reconstructed_slotspe import ReconstructedSlotSPE
from scripts.run_reconstructed_slotspe import NativeInputs
from scripts.slot_replay_helpers import ReaderTap

ROOT = Path(__file__).resolve().parents[1]
FOLD_RUNS = {
    0: ROOT / "local_evidence/recon_three_30ep",
    1: ROOT / "local_evidence/recon_three_fold1_30ep",
    2: ROOT / "local_evidence/recon_three_fold2_30ep",
    3: ROOT / "local_evidence/recon_three_fold3_30ep",
    4: ROOT / "local_evidence/recon_three_fold4_30ep",
}
FOLD_CACHES = {
    0: ROOT / "local_evidence/blca_f0_prepared",
    1: ROOT / "local_evidence/blca_5fold_prepared",
    2: ROOT / "local_evidence/blca_5fold_prepared",
    3: ROOT / "local_evidence/blca_5fold_prepared",
    4: ROOT / "local_evidence/blca_5fold_prepared",
}


@torch.no_grad()
def probe(fold, checkpoint_name, device):
    run, cache = FOLD_RUNS[fold], FOLD_CACHES[fold]
    receipt = json.loads((run / "receipt.json").read_text(encoding="utf-8"))
    manifest = json.loads((cache / "prepared/manifest.json").read_text(encoding="utf-8"))
    config = dict(receipt["config"])
    checkpoint = torch.load(run / checkpoint_name, weights_only=True, map_location="cpu")
    model = ReconstructedSlotSPE(
        checkpoint["patch_dim"], checkpoint["pathway_sizes"], **checkpoint["model_config"]
    ).to(device).eval()
    model.load_state_dict(checkpoint["state_dict"])

    val = manifest["folds"][str(fold)]["val"]
    boundaries = torch.tensor(checkpoint["boundaries"], dtype=torch.float64)
    store = PreparedStore(cache, manifest)
    adapter = NativeInputs(checkpoint["pathway_sizes"])
    tap = ReaderTap(model.pathology_reader)
    try:
        seed = int(config["seed"]) + 10000
        rng = torch.Generator().manual_seed(seed)
        coverage, top1 = [], []
        valid_masks = []
        for start in range(0, len(val), int(config["batch_size"])):
            group = val[start : start + int(config["batch_size"])]
            batch = scaled_batch(
                store, group, adapter, boundaries, config, device, generator=rng
            )
            tap.reset()
            model(batch["p"], batch["g"], batch["p_mask"], compute_missing=True)
            tap.commit()
            valid_masks.append(batch["p_mask"].cpu())
        distribution = tap.reads[10]  # [P, K, N]
        # Mass per patch summed over slots, restricted to valid patches.
        valid = torch.cat(valid_masks, dim=0)
        mass = distribution.double().sum(dim=1)  # [P, N]
        for index in range(mass.shape[0]):
            kept = mass[index][valid[index]]
            kept = kept / kept.sum()
            entropy = -(kept * kept.clamp_min(1e-30).log()).sum()
            coverage.append(float(torch.exp(entropy)))
            top1.append(float(kept.max()))
    finally:
        tap.restore()
    return {
        "fold": fold,
        "checkpoint": checkpoint_name,
        "effective_patches_read": sum(coverage) / len(coverage),
        "median_effective_patches_read": sorted(coverage)[len(coverage) // 2],
        "mean_top1_patch_share": sum(top1) / len(top1),
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--folds", type=int, nargs="+", default=[0, 1, 2, 3, 4])
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    device = torch.device(args.device)
    results = []
    for fold in args.folds:
        for name in ("best.pt", "last.pt"):
            result = probe(fold, name, device)
            results.append(result)
            print(
                f"fold {fold} {name}: effective patches read "
                f"{result['effective_patches_read']:.1f}, "
                f"top-1 share {result['mean_top1_patch_share']:.4f}",
                flush=True,
            )
    if args.output:
        args.output.write_text(
            json.dumps(results, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
        )


if __name__ == "__main__":
    main()

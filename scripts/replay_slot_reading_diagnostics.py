"""Replay the five-fold checkpoints and measure slot reading overlap and geometry.

Inference only: no training and no gradients. For every fold the best
checkpoint and the epoch-30 checkpoint are replayed on the same validation
split with the archived batch sampling rule. The pathology reader reads
patches and the omics reader reads pathway embeddings, so each modality is
measured inside its own domain.
"""

import argparse
import json
import sys
from pathlib import Path

sys.dont_write_bytecode = True
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import torch

from research_models.common_private_synergy.components.losses import discrete_hazard_nll
from research_models.common_private_synergy.patient_pilot_engine import PreparedStore
from research_models.sro_surv.engine import scaled_batch
from research_models.sro_surv.reconstructed_slotspe import ReconstructedSlotSPE
from scripts.run_reconstructed_slotspe import PREDICTIONS, NativeInputs
from scripts.slot_replay_helpers import ReaderTap, slot_geometry, summarize_reading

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
def replay(fold, checkpoint_name, device):
    run = FOLD_RUNS[fold]
    cache = FOLD_CACHES[fold]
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

    path_tap = ReaderTap(model.pathology_reader)
    omic_tap = ReaderTap(model.omics_reader)
    try:
        seed = int(config["seed"]) + 10000
        rng = torch.Generator().manual_seed(seed)
        cuda_devices = []
        if device.type == "cuda":
            cuda_devices = [
                device.index if device.index is not None else torch.cuda.current_device()
            ]
        with torch.random.fork_rng(devices=cuda_devices):
            torch.random.default_generator.manual_seed(seed)
            if cuda_devices:
                with torch.cuda.device(cuda_devices[0]):
                    torch.cuda.manual_seed(seed)
            losses = dict.fromkeys(PREDICTIONS, 0.0)
            risks = {key: [] for key in PREDICTIONS}
            events, times = [], []
            for start in range(0, len(val), int(config["batch_size"])):
                group = val[start : start + int(config["batch_size"])]
                batch = scaled_batch(
                    store, group, adapter, boundaries, config, device, generator=rng
                )
                path_tap.reset()
                omic_tap.reset()
                result = model(
                    batch["p"], batch["g"], batch["p_mask"], compute_missing=True
                )
                path_tap.commit()
                omic_tap.commit()
                for key, attr in PREDICTIONS.items():
                    logits = getattr(result, attr)
                    losses[key] += discrete_hazard_nll(
                        logits, batch["completed"], batch["event"], reduction="sum"
                    ).item()
                    risks[key].append(
                        (-(1 - logits.sigmoid()).cumprod(-1).sum(-1)).cpu()
                    )
                events.append(batch["event"].cpu())
                times.append(batch["time"].cpu())
    finally:
        path_tap.restore()
        omic_tap.restore()

    from sksurv.metrics import concordance_index_censored

    event = torch.cat(events).numpy()
    time = torch.cat(times).numpy()
    metrics = {}
    for key in PREDICTIONS:
        concordance = None
        if event.any():
            first_event = time[event].min()
            comparable = (time > first_event).any() or (time[~event] == first_event).any()
        else:
            comparable = False
        if comparable:
            concordance = float(
                concordance_index_censored(event, time, torch.cat(risks[key]).numpy())[0]
            )
        metrics[key] = {"NLL": losses[key] / len(val), "C_index": concordance}

    path_read = {
        str(step): summarize_reading(distribution)
        for step, distribution in sorted(path_tap.reads.items())
    }
    omic_read = {
        str(step): summarize_reading(distribution)
        for step, distribution in sorted(omic_tap.reads.items())
    }

    return {
        "fold": fold,
        "checkpoint": checkpoint_name,
        "checkpoint_epoch": int(checkpoint.get("epoch", -1)),
        "validation_metrics": metrics,
        "pathology_read": path_read,
        "omics_read": omic_read,
        "pathology_slots": slot_geometry(path_tap.slot_tensor()),
        "omics_slots": slot_geometry(omic_tap.slot_tensor()),
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--folds", type=int, nargs="+", default=[0, 1, 2, 3, 4])
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    torch.set_num_threads(4)
    device = torch.device(args.device)
    results = []
    for fold in args.folds:
        for name in ("best.pt", "last.pt"):
            result = replay(fold, name, device)
            results.append(result)
            observed = result["validation_metrics"]["observed"]
            print(
                f"fold {fold} {name} epoch {result['checkpoint_epoch']} "
                f"C={observed['C_index']} NLL={observed['NLL']}",
                flush=True,
            )
    if args.output:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(
            json.dumps(results, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
        )


if __name__ == "__main__":
    main()

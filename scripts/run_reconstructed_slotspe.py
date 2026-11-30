"""Train and compare all-slot SlotSPE with WSI-derived missing-omics embeddings."""

import argparse
import json
import math
import sys
import tempfile
from pathlib import Path

sys.dont_write_bytecode = True
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import torch
from sksurv.metrics import concordance_index_censored

from research_models.common_private_synergy.components.losses import discrete_hazard_nll
from research_models.common_private_synergy.patient_pilot import ROOT, private_path, sha
from research_models.common_private_synergy.patient_pilot_engine import (
    PreparedStore,
    fit_boundaries,
)
from research_models.common_private_synergy.pilot_split import validate_split
from research_models.common_private_synergy.scaled.engine import _save_checkpoint, _write_receipt
from research_models.sro_surv.engine import scaled_batch
from slotspe_proof.patient import _config, _manifest, _source_hashes
from slotspe_proof.slot_diversity_losses import warmup_factor


PREDICTIONS = {
    "observed": "logits",
    "reconstructed": "missing_logits",
    "pathology_only": "pathology_logits",
    "unattenuated_reconstruction": "unattenuated_missing_logits",
}


class NativeInputs:
    """Cast the native cache to model precision for the existing batch loader."""

    def __init__(self, pathway_sizes):
        # The shared loader uses this field to count pathways.
        self.pathway_mean = [0.0] * len(pathway_sizes)

    def patches_input(self, patches):
        return patches.float()

    def omics_input(self, pathways):
        return [pathway.float() for pathway in pathways]


def batches(store, ids, adapter, boundaries, config, device, generator):
    size = config["batch_size"]
    for start in range(0, len(ids), size):
        group = ids[start : start + size]
        yield group, scaled_batch(
            store, group, adapter, boundaries, config, device, generator=generator
        )


def predict(model, batch, *, collect_sro=False):
    return model(
        batch["p"], batch["g"], batch["p_mask"],
        compute_missing=True, collect_sro=collect_sro,
    )


def nll(logits, batch, *, reduction="mean"):
    return discrete_hazard_nll(
        logits, batch["completed"], batch["event"], reduction=reduction
    )


@torch.no_grad()
def evaluate(model, store, ids, adapter, boundaries, config, device):
    model.eval()
    seed = config["seed"] + 10000
    rng = torch.Generator().manual_seed(seed)
    losses = dict.fromkeys(PREDICTIONS, 0.0)
    risks = {key: [] for key in PREDICTIONS}
    events, times = [], []
    recon_total = 0.0
    cuda_devices = []
    if device.type == "cuda":
        cuda_devices = [device.index if device.index is not None else torch.cuda.current_device()]
    with torch.random.fork_rng(devices=cuda_devices):
        torch.random.default_generator.manual_seed(seed)
        if cuda_devices:
            with torch.cuda.device(cuda_devices[0]):
                torch.cuda.manual_seed(seed)
        for group, batch in batches(store, ids, adapter, boundaries, config, device, rng):
            result = predict(model, batch)
            recon_total += result.reconstruction_loss.item() * len(group)
            events.append(batch["event"].cpu())
            times.append(batch["time"].cpu())
            for key, attr in PREDICTIONS.items():
                logits = getattr(result, attr)
                losses[key] += nll(logits, batch, reduction="sum").item()
                risks[key].append((-(1 - logits.sigmoid()).cumprod(-1).sum(-1)).cpu())

    event = torch.cat(events).numpy()
    time = torch.cat(times).numpy()
    has_comparable_pair = False
    if event.any():
        first_event = time[event].min()
        # An event can be compared with later follow-up or censoring at the same time.
        has_comparable_pair = (time > first_event).any() or (time[~event] == first_event).any()
    metrics = {}
    for key in PREDICTIONS:
        concordance = None
        if has_comparable_pair:
            concordance = float(concordance_index_censored(
                event, time, torch.cat(risks[key]).numpy()
            )[0])
        metrics[key] = {"NLL": losses[key] / len(ids), "C_index": concordance}
    metrics["reconstruction_MSE"] = recon_total / len(ids)
    metrics["missing_gate"] = model.missing_gate_logits.sigmoid().cpu().tolist()
    return metrics


def run_fold(root, out, manifest, config, identity):
    from research_models.sro_surv.reconstructed_slotspe import ReconstructedSlotSPE

    fold = manifest["folds"][str(config["fold"])]
    train, val = fold["train"], fold["val"]
    sizes = manifest["omic_sizes"]
    boundaries = fit_boundaries(
        torch.tensor([manifest["patients"][i]["time"] for i in train], dtype=torch.float64),
        torch.tensor([manifest["patients"][i]["censor"] == 0 for i in train]),
        config["bins"],
    )
    manifest_path = root / "prepared/manifest.json"
    manifest_hash = sha(manifest_path)
    if json.loads(manifest_path.read_text(encoding="utf-8")) != manifest:
        raise RuntimeError("prepared manifest changed before training")

    torch.set_num_threads(config["torch_threads"])
    torch.manual_seed(config["seed"])
    device = torch.device(config["device"])
    if device.type == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA requested but unavailable")
    model_config = {key: config[key] for key in (
        "width", "slots", "iterations", "bins", "pooling", "uniform_mass", "sro_margin",
    )}
    model_config["read_rounds"] = list(range(1, config["iterations"] + 1))
    model_config["missing_weight_init"] = 0.25
    model_config["self_reconstruction"] = not config.get("cross_reconstruction_only", False)
    patch_dim = manifest["encoding_dim"]
    model = ReconstructedSlotSPE(patch_dim, sizes, **model_config).to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=config["lr"])
    rng = torch.Generator().manual_seed(config["seed"] + 9000)
    store = PreparedStore(root, manifest)
    adapter = NativeInputs(sizes)
    # Keep later sampling independent of pooling-specific parameter initialization.
    torch.manual_seed(config["seed"] + 1)
    code_hashes = {
        path: sha(ROOT / path) for path in (
            "scripts/run_reconstructed_slotspe.py",
            "research_models/sro_surv/reconstructed_slotspe.py",
            "research_models/sro_surv/slot_pool.py",
            "research_models/common_private_synergy/components/losses.py",
            "slotspe_proof/slot_diversity_losses.py",
        )
    }

    out.mkdir(parents=True, exist_ok=False)
    receipt = {
        "status": "running", "scope": config["scope"], "config": config,
        "model_config": model_config,
        "split_identity": identity, "prepared_manifest_SHA256": manifest_hash,
        "code_SHA256": code_hashes,
        "training_event_quantile_edges": boundaries.tolist(),
        "train_count": len(train), "validation_count": len(val),
        "model_parameters": sum(parameter.numel() for parameter in model.parameters()),
        "epoch_logs": [], "best": None, "last": None,
    }
    receipt_path = out / "receipt.json"
    _write_receipt(receipt_path, receipt)
    for epoch in range(1, config["epochs"] + 1):
        model.train()
        order = [train[i] for i in torch.randperm(len(train), generator=rng).tolist()]
        totals = {}
        sro_weight = config["sro_weight"] * warmup_factor(epoch, config["sro_warmup"])
        for group, batch in batches(store, order, adapter, boundaries, config, device, rng):
            optimizer.zero_grad(set_to_none=True)
            result = predict(model, batch, collect_sro=sro_weight > 0)
            observed = nll(result.logits, batch)
            missing = nll(result.missing_logits, batch)
            pathology = nll(result.pathology_logits, batch)
            recon = result.reconstruction_loss
            sro = sum(result.read_penalties.values(), observed.new_zeros(()))
            loss = (
                observed + config["missing_loss_weight"] * missing
                + config["pathology_loss_weight"] * pathology
                + config["reconstruction_loss_weight"] * recon + sro_weight * sro
            )
            if not torch.isfinite(loss):
                raise FloatingPointError("nonfinite training objective")
            loss.backward()
            optimizer.step()
            for key, value in {
                "observed_NLL": observed, "missing_NLL": missing, "pathology_NLL": pathology,
                "MSE": result.reconstruction_terms["wsi_to_omics_MSE"], "SRO": sro,
                "reconstruction_loss": recon, **result.reconstruction_terms,
            }.items():
                totals[key] = totals.get(key, 0.0) + value.item() * len(group)

        val_metrics = evaluate(model, store, val, adapter, boundaries, config, device)
        selection_score = (
            val_metrics["observed"]["NLL"]
            + config["missing_loss_weight"] * val_metrics["reconstructed"]["NLL"]
        )
        entry = {
            "epoch": epoch, "train": {key: total / len(train) for key, total in totals.items()},
            "sro_weight": sro_weight, "validation": val_metrics,
            "observed_plus_weighted_missing_validation_NLL": selection_score,
        }
        checkpoint = {
            "state_dict": model.state_dict(), "model_config": model_config,
            "patch_dim": patch_dim, "pathway_sizes": sizes, "epoch": epoch,
            "boundaries": boundaries, "config": config, "evaluation": val_metrics,
            "prepared_manifest_SHA256": manifest_hash, "split_identity": identity,
            "code_SHA256": code_hashes,
        }
        _save_checkpoint(out / "last.pt", checkpoint)
        if receipt["best"] is None or selection_score < receipt["best"]["observed_plus_weighted_missing_validation_NLL"]:
            _save_checkpoint(out / "best.pt", checkpoint)
            receipt["best"] = entry
        receipt["last"] = entry
        receipt["epoch_logs"].append(entry)
        _write_receipt(receipt_path, receipt)
        print(json.dumps(entry), flush=True)

    if sha(manifest_path) != manifest_hash:
        raise RuntimeError("prepared manifest changed during training")
    receipt["status"] = "complete"
    _write_receipt(receipt_path, receipt)
    return receipt


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--run", action="store_true", help="train one verified prepared fold")
    mode.add_argument("--smoke", action="store_true", help="train and evaluate invented data")
    parser.add_argument("--prepared-root", type=Path)
    parser.add_argument("--output-root", type=Path, help="fresh child of local_evidence")
    parser.add_argument("--fold", type=int, default=0)
    parser.add_argument("--epochs", type=int, default=30)
    parser.add_argument("--seed", type=int, default=3)
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--batch-size", type=int, default=4)
    parser.add_argument("--torch-threads", type=int, default=4)
    parser.add_argument("--patches", type=int, help="override the prepared patch sampling budget")
    parser.add_argument("--pooling", choices=("mean", "softmax", "temporal"), default="temporal")
    parser.add_argument("--uniform-mass", type=float, default=0.2)
    parser.add_argument("--lr", type=float, default=5e-4)
    parser.add_argument("--missing-loss-weight", type=float, default=0.5)
    parser.add_argument("--pathology-loss-weight", type=float, default=0.25)
    parser.add_argument("--reconstruction-loss-weight", type=float, default=0.01)
    parser.add_argument("--cross-reconstruction-only", action="store_true",
                        help="train a comparison arm with only WSI-to-omics reconstruction")
    parser.add_argument("--sro-weight", type=float, default=0.1)
    parser.add_argument("--sro-warmup", type=int, default=5)
    parser.add_argument("--sro-margin", type=float, default=0.9)
    args = parser.parse_args()

    config = {key: value for key, value in vars(args).items() if key not in (
        "run", "smoke", "prepared_root", "output_root",
    )}
    for key in ("epochs", "batch_size", "torch_threads"):
        if config[key] < 1:
            parser.error(f"--{key.replace('_', '-')} must be positive")
    if args.patches is not None and args.patches < 1:
        parser.error("--patches must be positive")
    if min(args.fold, args.seed, args.sro_warmup) < 0:
        parser.error("fold, seed and SRO warmup must be nonnegative")
    for key in ("missing_loss_weight", "pathology_loss_weight", "reconstruction_loss_weight", "sro_weight"):
        if not math.isfinite(config[key]) or config[key] < 0:
            parser.error(f"--{key.replace('_', '-')} must be finite and nonnegative")
    if not math.isfinite(args.lr) or args.lr <= 0:
        parser.error("--lr must be finite and positive")
    if not 0 <= args.uniform_mass <= 1 or not 0 <= args.sro_margin < 1:
        parser.error("uniform mass must be in [0, 1] and SRO margin in [0, 1)")
    config.update(width=256, slots=8, iterations=10, bins=4)
    if args.smoke:
        from research_models.sro_surv.reconstructed_slotspe import ReconstructedSlotSPE
        from scripts.check_scaled16_synthetic import invent_prepared

        config.update(
            scope="invented data smoke test", width=16, slots=3, iterations=2, bins=2,
            device="cpu", epochs=1, fold=0, patches=8, torch_threads=1,
        )
        with tempfile.TemporaryDirectory(prefix="slot-reconstruction-") as tmp:
            root = Path(tmp)
            manifest = invent_prepared(root, count=16)
            manifest["encoding_dim"] = 6
            _write_receipt(root / "prepared/manifest.json", manifest)
            out = root / "result"
            receipt = run_fold(root, out, manifest, config, {"schema": "invented_smoke_only"})
            checkpoint = torch.load(out / "last.pt", weights_only=True, map_location="cpu")
            if checkpoint["epoch"] != 1 or not (out / "best.pt").is_file():
                raise RuntimeError("smoke-check checkpoint verification failed")
            restored = ReconstructedSlotSPE(
                checkpoint["patch_dim"], checkpoint["pathway_sizes"], **checkpoint["model_config"]
            )
            restored.load_state_dict(checkpoint["state_dict"])
            replay = evaluate(
                restored, PreparedStore(root, manifest), manifest["folds"]["0"]["val"],
                NativeInputs(checkpoint["pathway_sizes"]), checkpoint["boundaries"],
                config, torch.device("cpu"),
            )
            if replay != receipt["last"]["validation"]:
                raise RuntimeError("smoke-check restored validation differs")
        print("Invented data training and four validation results reproduced from the saved checkpoint.")
        return
    if not args.run:
        print(json.dumps({"execution": False, "config": config}, indent=2))
        return
    if args.prepared_root is None or args.output_root is None:
        parser.error("--run requires --prepared-root and --output-root")
    out = private_path(args.output_root)
    if out.exists():
        raise FileExistsError("choose a fresh output root to preserve earlier runs")
    root = args.prepared_root.resolve()
    data = _config(json.loads((root / "resolved_config.json").read_text(encoding="utf-8")))
    if args.fold not in data["folds"]:
        parser.error("requested fold was not prepared")
    if _source_hashes(data) != _source_hashes({**data, "source_root": str(ROOT / "third_party/SlotSPE")}):
        raise RuntimeError("prepared SlotSPE provenance differs from this checkout")
    manifest = json.loads((root / "prepared/manifest.json").read_text(encoding="utf-8"))
    identity = validate_split(data, manifest)
    if _manifest(data, root, verify_cache=True) != manifest:
        raise RuntimeError("prepared manifest changed during admission")
    if not manifest.get("patch_policy", "").startswith("Every real patch is cached"):
        raise ValueError("full-real-patch cache required")
    config.update(
        scope="paired development validation with simulated RNA missingness", study=data["study"],
        endpoint=data["label_col"], splits_dir=data["splits_dir"], patches=args.patches or data["patches"],
    )
    run_fold(root, out, manifest, config, identity)
    print(f"Run completed. Receipt at {out / 'receipt.json'}")


if __name__ == "__main__":
    main()

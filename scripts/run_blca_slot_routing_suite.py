"""Run or summarize the paired BLCA pathology slot routing experiment."""

import argparse
import json
import math
from pathlib import Path
import subprocess
import sys

sys.dont_write_bytecode = True
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import torch
from sksurv.metrics import concordance_index_censored

from research_models.common_private_synergy.patient_pilot import private_path, sha
from research_models.common_private_synergy.patient_pilot_engine import PreparedStore
from research_models.sro_surv.reconstructed_slotspe import EXPERIMENT_ARMS
from scripts.replay_slot_reading_diagnostics import FOLD_CACHES, FOLD_RUNS
from scripts.run_reconstructed_slotspe import NativeInputs, PREDICTIONS, batches, nll, restore_model
from scripts.slot_replay_helpers import slot_geometry


def read_json(path):
    return json.loads(path.read_text(encoding="utf-8"))


def run_arms(args):
    suite = private_path(args.suite_root)
    manifest_path = args.prepared_root / "prepared/manifest.json"
    manifest_hash = sha(manifest_path)
    for arm in args.arms:
        output = suite / arm
        if output.exists():
            receipt = read_json(output / "receipt.json")
            check_arm(receipt, arm, manifest_hash)
            if not all((output / name).is_file() for name in ("best.pt", "last.pt")):
                raise FileNotFoundError(f"{arm}: missing checkpoints in an existing run")
            if any(sha(ROOT / path) != expected for path, expected in receipt["code_SHA256"].items()):
                raise ValueError(f"{arm}: existing checkpoints use different source code")
            print(f"{arm}: complete, keeping its existing checkpoints", flush=True)
            continue
        command = [
            sys.executable, "-X", "utf8", "-B", str(ROOT / "scripts/run_reconstructed_slotspe.py"),
            "--run", "--experiment-arm", arm, "--feature-encoder", "uni",
            "--prepared-root", str(args.prepared_root.resolve()), "--output-root", str(output),
            "--fold", "0", "--epochs", "30", "--seed", "3", "--patches", "4096",
            "--batch-size", "8", "--device", args.device, "--torch-threads", str(args.torch_threads),
        ]
        print(f"{arm}: training", flush=True)
        subprocess.run(command, cwd=ROOT, check=True)


def check_arm(receipt, arm, manifest_hash):
    config = receipt["config"]
    expected = {
        "experiment_arm": arm, "fold": 0, "seed": 3, "epochs": 30,
        "patches": 4096, "feature_encoder": "uni", "validation_patches": "all",
        "batch_size": 8, "cross_reconstruction_only": False, "missing_loss_weight": 0.5,
        "slots": 8, "iterations": 10, "width": 256, "bins": 4, "sro_margin": 0.9,
        "sro_warmup": 5, "sro_weight": 0.1 if arm == "A1" else 0.0,
    }
    mismatch = [key for key, value in expected.items() if config.get(key) != value]
    if mismatch:
        raise ValueError(f"{arm}: mismatched configuration fields: {', '.join(mismatch)}")
    if receipt["prepared_manifest_SHA256"] != manifest_hash:
        raise ValueError(f"{arm}: cache manifest hash differs")
    epochs = [entry["epoch"] for entry in receipt["epoch_logs"]]
    if receipt["status"] != "complete" or epochs != list(range(1, 31)):
        raise ValueError(f"{arm}: incomplete run; preserve its output and use a fresh suite directory")


class ReadingSummary:
    """Aggregate per-patient BC over active, evaluable slot pairs."""

    def __init__(self):
        self.rounds = {}
        self.slots = []

    def observe(self, step, weights, mask):
        expected = mask[:, None, None, :]
        probability = weights.detach().float().masked_fill(~expected, 0).mean(dim=1)
        mass = probability.sum(dim=-1)
        active = mass > 0
        distribution = probability / mass.clamp_min(1e-12).unsqueeze(-1)
        root = distribution.sqrt()
        gram = (root @ root.transpose(-2, -1)).clamp(0, 1)
        pairs = torch.triu_indices(gram.shape[-1], gram.shape[-1], 1, device=gram.device)
        valid_pairs = (
            active[:, pairs[0]] & active[:, pairs[1]] & (mask.sum(dim=-1) > 1).unsqueeze(-1)
        )
        count = valid_pairs.sum(dim=-1)
        eligible = count > 0
        bc = gram[:, pairs[0], pairs[1]]
        bc_avg = (bc * valid_pairs).sum(dim=-1) / count.clamp_min(1)
        sat_avg = ((bc >= 0.99) & valid_pairs).sum(dim=-1) / count.clamp_min(1)
        totals = self.rounds.setdefault(step, [0, 0, 0.0, 0.0, 0, 0])
        totals[0] += mask.shape[0]
        totals[1] += int(eligible.sum())
        totals[2] += float(bc_avg[eligible].sum())
        totals[3] += float(sat_avg[eligible].sum())
        totals[4] += int(active.sum())
        totals[5] += int((mask.sum(dim=-1) == 1).sum())

    def results(self, arm):
        rounds = {}
        for step, (patients, evaluable, bc, sat, active, single) in sorted(self.rounds.items()):
            rounds[str(step)] = {
                "patients": patients, "BC_evaluable_patients": evaluable,
                "single_patch_patients": single, "mean_active_slots": active / patients,
                "mean_pair_BC": bc / evaluable if evaluable else None,
                "saturated_pair_fraction": sat / evaluable if evaluable else None,
            }
        slots = torch.cat(self.slots)
        if arm and arm.startswith("B"):
            slots = slots[:, 1:]
        return {"rounds": rounds, "slot_geometry": slot_geometry(slots)}


def compare_recorded(recorded, measured):
    for view, metrics in measured.items():
        for name, value in metrics.items():
            reference = recorded[view][name]
            if value is None or reference is None:
                matches = value is reference
            else:
                matches = math.isclose(value, reference, rel_tol=2e-6, abs_tol=2e-6)
            if not matches:
                raise ValueError(f"checkpoint replay mismatch for {view}.{name}: {value} / {reference}")


def accumulate(result, batch, totals):
    for view, attr in PREDICTIONS.items():
        logits = getattr(result, attr)
        totals[view]["loss"] += nll(logits, batch, reduction="sum").item()
        risk = -(1 - logits.sigmoid()).cumprod(-1).sum(-1)
        totals[view]["risks"].append(risk.detach().cpu())


def summarize_predictions(totals, events, times):
    event = torch.cat(events).numpy()
    time = torch.cat(times).numpy()
    comparable = False
    if event.any():
        first = time[event].min()
        comparable = (time > first).any() or (time[~event] == first).any()
    final = {}
    for view, stats in totals.items():
        concordance = None
        if comparable:
            risk = torch.cat(stats["risks"]).numpy()
            concordance = float(concordance_index_censored(event, time, risk)[0])
        final[view] = {"C_index": concordance, "NLL": stats["loss"] / len(event)}
    return final


@torch.no_grad()
def replay(checkpoint_path, cache, manifest, receipt, device, *, diagnostics=True):
    checkpoint = torch.load(checkpoint_path, weights_only=True, map_location="cpu")
    config = receipt["config"]
    expected_manifest = sha(cache / "prepared/manifest.json")
    if expected_manifest != receipt["prepared_manifest_SHA256"]:
        raise ValueError(f"{checkpoint_path.name}: cache differs from training receipt")
    if checkpoint.get("config") != config:
        raise ValueError(f"{checkpoint_path.name}: checkpoint configuration differs from its receipt")
    identity = receipt.get("split_identity", {}).get("identity_sha256")
    checkpoint_identity = checkpoint.get("split_identity", {}).get("identity_sha256")
    if checkpoint.get("prepared_manifest_SHA256") != expected_manifest or checkpoint_identity != identity:
        raise ValueError(f"{checkpoint_path.name}: checkpoint does not match its training receipt")
    model = restore_model(checkpoint, device).eval()
    arm = config.get("experiment_arm")
    intervention = "global" if arm and arm.startswith("B") else "mean"
    variants = ["original", intervention]
    if arm == "B11":
        variants.append("no_residual")
    totals = {variant: {view: {"loss": 0.0, "risks": []} for view in PREDICTIONS} for variant in variants}
    logit_diffs = {variant: {view: [0.0, 0.0, 0] for view in PREDICTIONS} for variant in variants[1:]}
    reading = ReadingSummary()
    val = manifest["folds"][str(config["fold"])]["val"]
    adapter = NativeInputs(checkpoint["pathway_sizes"])
    store = PreparedStore(cache, manifest)
    events, times = [], []
    cuda_devices = []
    if device.type == "cuda":
        cuda_devices = [device.index if device.index is not None else torch.cuda.current_device()]
    seed = config["seed"] + 10000
    generator = torch.Generator().manual_seed(seed)
    peak_transport_error = 0.0

    with torch.random.fork_rng(devices=cuda_devices):
        torch.random.default_generator.manual_seed(seed)
        if cuda_devices:
            with torch.cuda.device(cuda_devices[0]):
                torch.cuda.manual_seed(seed)
        for _, batch in batches(
            store, val, adapter, checkpoint["boundaries"], config, device, generator,
            all_patches=config.get("validation_patches") == "all",
        ):
            events.append(batch["event"].cpu())
            times.append(batch["time"].cpu())

            def read(step, weights):
                reading.observe(step, weights, batch["p_mask"])

            def slots(values):
                reading.slots.append(values.detach().cpu())

            args = (batch["p"], batch["g"], batch["p_mask"])
            with torch.random.fork_rng(devices=cuda_devices):
                baseline = model(
                    *args, compute_missing=True, pathology_on_read=read if diagnostics else None,
                    pathology_on_slots=slots if diagnostics else None,
                )
                error = getattr(model.pathology_reader, "last_transport_residual", None)
                if error is not None:
                    peak_transport_error = max(peak_transport_error, float(error.max()))
            accumulate(baseline, batch, totals["original"])

            for index, variant in enumerate(variants[1:], 1):
                with torch.random.fork_rng(devices=cuda_devices, enabled=index < len(variants) - 1):
                    modified = model(*args, compute_missing=True, pathology_intervention=variant)
                accumulate(modified, batch, totals[variant])
                for view, attr in PREDICTIONS.items():
                    difference = (getattr(modified, attr) - getattr(baseline, attr)).abs()
                    result = logit_diffs[variant][view]
                    result[0] += float(difference.double().sum())
                    result[1] = max(result[1], float(difference.max()))
                    result[2] += difference.numel()

    scores = {variant: summarize_predictions(values, events, times) for variant, values in totals.items()}
    entry = receipt["best" if checkpoint_path.name == "best.pt" else "last"]
    if checkpoint["epoch"] != entry["epoch"]:
        raise ValueError(f"{checkpoint_path.name}: checkpoint epoch differs from recorded epoch")
    compare_recorded(entry["validation"], scores["original"])
    result = {
        "epoch": checkpoint["epoch"],
        "metrics": scores["original"],
        "interventions": {},
    }
    for variant in variants[1:]:
        result["interventions"][variant] = {
            "metrics": scores[variant],
            "logit_delta": {
                view: {"mean_abs": total / count, "max_abs": maximum}
                for view, (total, maximum, count) in logit_diffs[variant].items()
            },
            "metric_delta": {
                view: {
                    key: value - scores["original"][view][key]
                    if value is not None and scores["original"][view][key] is not None else None
                    for key, value in values.items()
                } for view, values in scores[variant].items()
            },
        }
    if diagnostics:
        result["pathology"] = reading.results(arm)
        if arm in ("B6", "B7"):
            result["max_transport_marginal_residual"] = peak_transport_error
    return result


def safe_config(config):
    # Receipts may carry machine-local paths. Publish scalar experiment settings only.
    allowed = (
        "batch_size", "bins", "cross_reconstruction_only", "epochs", "experiment_arm",
        "feature_encoder", "fold", "iterations", "lr", "missing_loss_weight", "patches",
        "pathology_loss_weight", "pooling", "reconstruction_loss_weight", "seed", "slots",
        "sro_margin", "sro_warmup", "sro_weight", "validation_patches", "width",
    )
    return {key: config[key] for key in allowed if key in config}


def summarize_suite(args, device):
    suite = private_path(args.suite_root)
    cache = args.prepared_root.resolve()
    manifest_path = cache / "prepared/manifest.json"
    manifest = read_json(manifest_path)
    manifest_hash = sha(manifest_path)
    entries = []
    comparison_id = None
    for arm in args.arms:
        run = suite / arm
        receipt = read_json(run / "receipt.json")
        check_arm(receipt, arm, manifest_hash)
        config = safe_config(receipt["config"])
        shared_config = {
            key: value for key, value in config.items() if key not in ("experiment_arm", "sro_weight")
        }
        paired = (
            receipt["split_identity"]["identity_sha256"], receipt["training_event_quantile_edges"],
            receipt["train_count"], receipt["validation_count"], receipt["code_SHA256"],
            receipt["initial_shared_parameter_SHA256"], shared_config,
        )
        if comparison_id is not None and paired != comparison_id:
            raise ValueError(f"{arm}: split, shared model initialization, config or source differ")
        comparison_id = paired
        print(f"{arm}: replaying best and last", flush=True)
        entries.append({
            "arm": arm, "config": config,
            "routing_prior_config": receipt.get("routing_prior_config"),
            "epoch_logs": receipt["epoch_logs"], "code_SHA256": receipt["code_SHA256"],
            "full_patch_preflight": receipt.get("full_patch_preflight"),
            "best": replay(run / "best.pt", cache, manifest, receipt, device),
            "last": replay(run / "last.pt", cache, manifest, receipt, device),
        })
    return {
        "scope": "BLCA DSS fold 0 seed 3, UNI, 4096 training patches and all validation patches",
        "prepared_manifest_SHA256": manifest_hash, "split_identity_sha256": comparison_id[0],
        "training_event_quantile_edges": comparison_id[1],
        "train_count": comparison_id[2], "validation_count": comparison_id[3],
        "initial_shared_parameter_SHA256": comparison_id[5],
        "arms": entries,
    }


def replay_legacy(device):
    results = []
    for fold in FOLD_RUNS:
        run, cache = FOLD_RUNS[fold], FOLD_CACHES[fold]
        print(f"legacy fold {fold}: replaying best", flush=True)
        receipt = read_json(run / "receipt.json")
        manifest = read_json(cache / "prepared/manifest.json")
        result = replay(run / "best.pt", cache, manifest, receipt, device, diagnostics=False)
        results.append({"fold": fold, "result": result})
    return {"scope": "archived UNI2-h five-fold best checkpoint mean replacement", "folds": results}


def write_table(data, path):
    def number(value):
        return f"{value:.4f}" if value is not None else "—"

    rows = [
        "| Arm | Best epoch | WSI C-index | Observed C-index | BC ≥ 0.99 | Slot cosine |",
        "|---|---:|---:|---:|---:|---:|",
    ]
    for entry in data["arms"]:
        best = entry["best"]
        metrics = best["metrics"]
        pathology = best["pathology"]
        values = [
            entry["arm"], best["epoch"], number(metrics["pathology_only"]["C_index"]),
            number(metrics["observed"]["C_index"]),
            number(pathology["rounds"]["10"]["saturated_pair_fraction"]),
            number(pathology["slot_geometry"]["mean_pair_cosine"]),
        ]
        rows.append("| " + " | ".join(map(str, values)) + " |")
    path.write_text("\n".join(rows) + "\n", encoding="utf-8")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=("run", "summarize", "legacy-replay"))
    parser.add_argument("--prepared-root", type=Path)
    parser.add_argument("--suite-root", type=Path)
    parser.add_argument("--arms", nargs="+", choices=EXPERIMENT_ARMS, default=EXPERIMENT_ARMS)
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--torch-threads", default=4, type=int)
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    if args.torch_threads < 1 or len(set(args.arms)) != len(args.arms):
        parser.error("use a positive thread count and unique arms")
    if args.mode != "legacy-replay" and (args.prepared_root is None or args.suite_root is None):
        parser.error("run and summarize require --prepared-root and --suite-root")
    if args.mode != "run" and args.output is None:
        parser.error("summarize and legacy-replay require --output")
    if args.mode == "run":
        run_arms(args)
        return
    torch.set_num_threads(args.torch_threads)
    device = torch.device(args.device)
    result = summarize_suite(args, device) if args.mode == "summarize" else replay_legacy(device)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(result, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    if args.mode == "summarize":
        write_table(result, args.output.with_suffix(".md"))
    print(f"Written {args.output}", flush=True)


if __name__ == "__main__":
    main()

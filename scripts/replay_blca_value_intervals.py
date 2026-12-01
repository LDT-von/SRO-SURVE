"""Replay the BLCA fold 0 validation set and archive each intact pathology trajectory."""

import argparse
from collections import Counter, defaultdict
import math
from pathlib import Path
import sys
from tempfile import mkdtemp

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from research_models.common_private_synergy.patient_pilot import private_path, sha, write
from research_models.common_private_synergy.patient_pilot_engine import PreparedStore
from scripts.run_blca_slot_routing_suite import accumulate, check_arm, read_json, safe_config, summarize_predictions
from scripts.run_reconstructed_slotspe import NativeInputs, PREDICTIONS, batches, restore_model


ARMS = ("A0", "A1", "B8", "value_interval_read", "value_interval")
CHECKPOINTS = ("best", "last")
INTERVENTIONS = {"original": None, "mean": "mean", "global_read": "global_read"}
DUPLICATE_CUTOFF = 0.99
READOUT_FIELDS = ("observed", "pathology_only", "reconstructed")
SELECTION = "observed_plus_weighted_missing_validation_NLL"


def components(similar):
    """Count components of the graph connecting rows above the duplicate cutoff."""
    remaining = set(range(len(similar)))
    count = 0
    while remaining:
        frontier = [remaining.pop()]
        count += 1
        while frontier:
            neighbors = remaining.intersection(np.flatnonzero(similar[frontier.pop()]))
            remaining.difference_update(neighbors)
            frontier.extend(neighbors)
    return count


def cosine(rows):
    norm = np.linalg.norm(rows, axis=-1)
    unit = rows / np.maximum(norm[:, None], 1e-12)
    return np.clip(unit @ unit.T, -1, 1), norm


def pairs_geometry(rows, name):
    gram, norm = cosine(rows)
    duplicate = gram >= DUPLICATE_CUTOFF
    duplicate |= (norm[:, None] <= 1e-12) & (norm <= 1e-12)
    pairs = np.triu_indices(len(rows), 1)
    pair_cos = gram[pairs]
    return {
        f"{name}_effective_direction_groups": components(duplicate),
        f"{name}_mean_cosine": float(pair_cos.mean()) if len(pair_cos) else None,
        f"{name}_max_cosine": float(pair_cos.max()) if len(pair_cos) else None,
        f"{name}_min_l2": float(np.linalg.norm(rows[pairs[0]] - rows[pairs[1]], axis=-1).min())
        if len(pair_cos) else None,
    }


def round_geometry(weights, values, states, groups):
    active = groups >= 0
    _, first = np.unique(groups[active], return_index=True)
    representatives = np.flatnonzero(active)[first]
    probability = weights[:, representatives].mean(axis=0, dtype=np.float64)
    patch_count = weights.shape[-1]
    metrics = {
        "recurrent_positions": len(groups), "positive_read_positions": int(active.sum()),
        "active_groups": len(representatives), "effective_read_groups": len(representatives),
        "mean_pair_BC": None, "saturated_pair_fraction": None, "max_pair_BC": None,
    }
    if len(representatives):
        mass = probability.sum(-1, keepdims=True)
        if not (mass > 0).all():
            raise ValueError("active reader group has zero probability mass")
        root = np.sqrt(probability / mass)
        overlap = np.clip(root @ root.T, 0, 1)
        duplicate = overlap >= DUPLICATE_CUTOFF
        metrics["effective_read_groups"] = components(duplicate)
        off = overlap[np.triu_indices(len(overlap), 1)]
        if len(off) and patch_count > 1:
            metrics.update(
                mean_pair_BC=float(off.mean()), saturated_pair_fraction=float((off >= DUPLICATE_CUTOFF).mean()),
                max_pair_BC=float(off.max()),
            )
    metrics.update(pairs_geometry(values[representatives].astype(np.float64), "U"))
    metrics.update(pairs_geometry(states[representatives].astype(np.float64), "S"))
    return metrics


class Trace:
    def __init__(self, arm, valid, total_rounds):
        self.arm = arm
        self.valid = valid.detach().cpu().numpy()
        self.total_rounds = total_rounds
        self.steps = []

    def collect(self, step, weights, updates, slots, groups):
        if step != len(self.steps) + 1:
            raise ValueError("reader callback skipped or repeated a round")
        if self.arm.startswith("value_interval"):
            weights = weights[:, :1]  # All heads have exactly the same A.
        arrays = [tensor[0].detach().cpu().numpy() for tensor in (weights, updates, slots, groups)]
        self.steps.append((arrays[0][..., self.valid], *arrays[1:]))

    def save(self, path, final_reader_slots):
        if len(self.steps) != self.total_rounds:
            raise ValueError(f"expected {self.total_rounds} recurrent pathology rounds")
        arrays = dict(zip(("A", "U", "S", "groups"), map(np.stack, zip(*self.steps))))
        states = final_reader_slots[0].detach().cpu().numpy()
        if self.arm == "B8":
            arrays["nonrecurrent_global_S"] = states[0]
            states = states[1:]
        np.testing.assert_array_equal(states, arrays["S"][-1])
        if not all(np.isfinite(arrays[key]).all() for key in ("A", "U", "S")):
            raise FloatingPointError("reader emitted a nonfinite trace")
        summaries = [round_geometry(*step) for step in self.steps]
        with path.open("xb") as stream:
            np.savez_compressed(stream, **arrays)
        return summaries


def summarize_rounds(rows):
    rounds = {}
    for step, patients in sorted(rows.items()):
        summary = {"patients": len(patients)}
        for name in patients[0]:
            values = [row[name] for row in patients if row[name] is not None]
            summary[name] = math.fsum(values) / len(values) if values else None
        for name in ("active_groups", "effective_read_groups", "U_effective_direction_groups",
                     "S_effective_direction_groups"):
            summary[f"{name}_histogram"] = dict(sorted(Counter(row[name] for row in patients).items()))
        summary["BC_evaluable_patients"] = sum(row["mean_pair_BC"] is not None for row in patients)
        summary["S_evaluable_patients"] = sum(row["S_mean_cosine"] is not None for row in patients)
        rounds[str(step)] = summary
    return rounds


def validate_receipts(runs, manifest, manifest_hash):
    config = manifest["preparation_config"]
    if config.get("feature_encoder") != "uni" or manifest["encoding_dim"] != 1024:
        raise ValueError("replay requires the prepared 1024-dimensional UNI cache")
    fold = manifest["folds"]["0"]
    expected_counts = (len(fold["train"]), len(fold["val"]))
    receipts = {}
    match = None
    for arm, directory in runs.items():
        receipt = read_json(directory / "receipt.json")
        check_arm(receipt, arm, manifest_hash)
        if (receipt["train_count"], receipt["validation_count"]) != expected_counts:
            raise ValueError(f"{arm}: prepared sample counts differ from receipt")
        if receipt["config"].get("endpoint") != "survival_months_dss" or receipt["config"].get("study") != "blca":
            raise ValueError(f"{arm}: receipt is not for BLCA DSS")
        ledger = receipt["epoch_logs"]
        best = min(ledger, key=lambda entry: (entry[SELECTION], entry["epoch"]))
        if receipt["best"] != best or receipt["last"] != ledger[-1]:
            raise ValueError(f"{arm}: recorded checkpoint selection differs from its epoch ledger")
        settings = {
            name: value for name, value in safe_config(receipt["config"]).items()
            if name not in ("experiment_arm", "sro_weight")
        }
        current = (
            receipt["split_identity"]["identity_sha256"], receipt["training_event_quantile_edges"],
            receipt["initial_shared_parameter_SHA256"], settings,
        )
        if match is not None and current != match:
            raise ValueError(f"{arm}: split, time bins, initial shared parameters or matched settings differ")
        match = current
        receipts[arm] = receipt
    return receipts


def checked_checkpoint(path, receipt, selected):
    checkpoint = torch.load(path, weights_only=True, map_location="cpu")
    for name in ("config", "model_config", "prepared_manifest_SHA256", "split_identity", "code_SHA256"):
        if checkpoint[name] != receipt[name]:
            raise ValueError(f"{path}: checkpoint {name} does not match its training receipt")
    entry = receipt[selected]
    if checkpoint["epoch"] != entry["epoch"] or checkpoint["evaluation"] != entry["validation"]:
        raise ValueError(f"{path}: checkpoint epoch or recorded evaluation differs from receipt")
    boundaries = checkpoint.get("boundaries")
    if not isinstance(boundaries, torch.Tensor) or boundaries.tolist() != receipt["training_event_quantile_edges"]:
        raise ValueError(f"{path}: checkpoint time bins differ from receipt")
    if not checkpoint.get("state_dict"):
        raise ValueError(f"{path}: checkpoint has no model state")
    return checkpoint


def metric_delta(scores, baseline):
    return {
        view: {
            key: value - baseline[view][key]
            if value is not None and baseline[view][key] is not None else None
            for key, value in stats.items()
        }
        for view, stats in scores.items()
    }


@torch.no_grad()
def replay(arm, checkpoint, receipt, store, device, output):
    config = receipt["config"]
    model = restore_model(checkpoint, device).eval()
    adapter = NativeInputs(checkpoint["pathway_sizes"])
    val = store.manifest["folds"]["0"]["val"]
    cuda = []
    if device.type == "cuda":
        cuda = [device.index if device.index is not None else torch.cuda.current_device()]
    seed = config["seed"] + 10000
    generator = torch.Generator().manual_seed(seed)
    totals = {name: {view: {"loss": 0.0, "risks": []} for view in PREDICTIONS} for name in INTERVENTIONS}
    deltas = {name: {view: [0.0, 0.0, 0] for view in PREDICTIONS} for name in INTERVENTIONS if name != "original"}
    rounds = defaultdict(list)
    events, times, index = [], [], []
    trace_dir = output / "trajectories"
    trace_dir.mkdir()
    with torch.random.fork_rng(devices=cuda):
        torch.random.default_generator.manual_seed(seed)
        if cuda:
            with torch.cuda.device(cuda[0]):
                torch.cuda.manual_seed(seed)
        inputs = batches(store, val, adapter, checkpoint["boundaries"], config, device, generator, all_patches=True)
        for ordinal, (_, batch) in enumerate(inputs):
            events.append(batch["event"].cpu())
            times.append(batch["time"].cpu())
            trace = Trace(arm, batch["p_mask"][0], config["iterations"])
            final = []
            args = (batch["p"], batch["g"], batch["p_mask"])
            cpu_rng = torch.get_rng_state()
            cuda_rng = torch.cuda.get_rng_state(cuda[0]) if cuda else None
            original = model(*args, compute_missing=True, pathology_on_step=trace.collect, pathology_on_slots=final.append)
            accumulate(original, batch, totals["original"])
            name = f"{ordinal:03d}.npz"
            patient_rounds = trace.save(trace_dir / name, final[0])
            index.append({"validation_ordinal": ordinal, "file": name, "rounds": patient_rounds})
            for step, metrics in enumerate(patient_rounds, start=1):
                rounds[step].append(metrics)
            for name, intervention in list(INTERVENTIONS.items())[1:]:
                with torch.random.fork_rng(devices=cuda):
                    torch.set_rng_state(cpu_rng)
                    if cuda:
                        torch.cuda.set_rng_state(cuda_rng, cuda[0])
                    edited = model(*args, compute_missing=True, pathology_intervention=intervention)
                accumulate(edited, batch, totals[name])
                for view, attribute in PREDICTIONS.items():
                    difference = (getattr(edited, attribute) - getattr(original, attribute)).abs()
                    delta = deltas[name][view]
                    delta[0] += float(difference.double().sum())
                    delta[1] = max(delta[1], float(difference.max()))
                    delta[2] += difference.numel()

    if len(index) != len(val):
        raise RuntimeError("validation replay did not visit all patients")
    metrics = {name: summarize_predictions(total, events, times) for name, total in totals.items()}
    write(output / "trajectory_index.json", {
        "patient_index": "zero-based position within the exact fold 0 validation manifest",
        "A_shape": "round, head, recurrent slot, valid patch (in input order)",
        "A_head_storage": "one exactly shared row per slot" if arm.startswith("value_interval") else "all heads",
        "active_groups": "equal nonnegative IDs indicate identical structural groups; -1 identifies inactive rows",
        "U_S_shape": "round, recurrent slot, effective GRU width",
        "groups_shape": "round, recurrent slot",
        "B8_note": "trajectory arrays include only seven recurrent local slots; nonrecurrent_global_S is the eighth input to the head",
        "patients": index,
    })
    return {
        "epoch": checkpoint["epoch"],
        "recorded_validation": {view: checkpoint["evaluation"][view] for view in PREDICTIONS},
        "replay_minus_recorded": metric_delta(metrics["original"], checkpoint["evaluation"]),
        "metrics": metrics,
        "intervention_minus_original": {
            name: metric_delta(metrics[name], metrics["original"]) for name in deltas
        },
        "intervention_logit_changes": {
            name: {view: {"mean_abs": total / count, "max_abs": max_abs}
                   for view, (total, max_abs, count) in views.items()}
            for name, views in deltas.items()
        },
        "rounds": summarize_rounds(rounds),
    }


def markdown(aggregate):
    rows = [
        "# BLCA DSS fold 0 validation replay",
        "",
        "Active groups count structural evidence groups after removing duplicate copies and inactive rows.",
        "Effective read or direction groups are connected components at BC or cosine ≥ 0.99.",
        "",
        "| Arm | Checkpoint | Epoch | Intervention | Full NLL | Full C-index | WSI NLL | WSI C-index | Reconstructed NLL | Reconstructed C-index |",
        "| --- | --- | ---: | --- | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    for arm, results in aggregate["results"].items():
        for selected, result in results.items():
            for name, scores in result["metrics"].items():
                values = [scores[view][key] for view in READOUT_FIELDS for key in ("NLL", "C_index")]
                display = ["—" if value is None else f"{value:.6f}" for value in values]
                rows.append("| " + " | ".join((arm, selected, str(result["epoch"]), name, *display)) + " |")
    rows.extend([
        "",
        "| Arm | Checkpoint | Round | Active groups | Effective read groups | Mean BC | Saturated pairs | Mean U cosine | Mean S cosine | Effective S directions |",
        "| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
    ])
    columns = ("active_groups", "effective_read_groups", "mean_pair_BC", "saturated_pair_fraction",
               "U_mean_cosine", "S_mean_cosine", "S_effective_direction_groups")
    for arm, results in aggregate["results"].items():
        for selected, result in results.items():
            for step, values in result["rounds"].items():
                display = ["—" if values[key] is None else f"{values[key]:.6f}" for key in columns]
                rows.append("| " + " | ".join((arm, selected, step, *display)) + " |")
    return ("\n".join(rows) + "\n").encode("utf-8")


def write_summary(output, aggregate):
    provisional = output / ".comparison.json"
    write(provisional, aggregate)
    provisional.replace(output / "comparison.json")
    provisional = output / ".comparison.md"
    provisional.write_bytes(markdown(aggregate))
    provisional.replace(output / "comparison.md")


def run(options, runs):
    torch.set_num_threads(options.torch_threads)
    device = torch.device(options.device)
    output = private_path(options.output_root)
    cache = options.prepared_root.resolve()
    manifest_path = cache / "prepared/manifest.json"
    manifest_hash = sha(manifest_path)
    manifest = read_json(manifest_path)
    receipts = validate_receipts(runs, manifest, manifest_hash)
    store = PreparedStore(cache, manifest)
    reference = next(iter(receipts.values()))
    header = {
        "scope": "BLCA DSS development validation, fold 0, UNI features, seed 3",
        "prepared_manifest_SHA256": manifest_hash,
        "split_identity_sha256": reference["split_identity"]["identity_sha256"],
        "initial_shared_parameter_SHA256": reference["initial_shared_parameter_SHA256"],
        "train_count": reference["train_count"],
        "validation_count": reference["validation_count"],
        "selection": "minimum observed validation NLL + 0.5 * reconstructed validation NLL, earlier epoch breaks ties",
        "duplicate_threshold_BC_or_cosine": DUPLICATE_CUTOFF,
        "device": str(device),
        "torch_version": torch.__version__,
        "interventions": {
            "mean": "broadcast mean of eight final pathology slots before the head",
            "global_read": "uniform all-patch reading each round with shared initial state; bypass B8 prior",
        },
    }
    output.mkdir(parents=True, exist_ok=True)
    summary_path = output / "comparison.json"
    aggregate = read_json(summary_path) if summary_path.is_file() else {**header, "results": {}}
    if any(aggregate[key] != value for key, value in header.items()):
        raise ValueError("existing replay directory belongs to a different cache or device")
    for arm, directory in runs.items():
        receipt = receipts[arm]
        for selected in options.checkpoint or CHECKPOINTS:
            path = directory / f"{selected}.pt"
            checkpoint_hash = sha(path)
            destination = output / arm / selected
            metrics = destination / "metrics.json"
            if metrics.is_file():
                result = read_json(metrics)
                if result["checkpoint_SHA256"] != checkpoint_hash:
                    raise ValueError(f"{arm} {selected}: an existing replay used a different checkpoint")
            else:
                destination.parent.mkdir(exist_ok=True)
                pending = Path(mkdtemp(prefix=f".{selected}-", dir=destination.parent))
                print(f"{arm} {selected} replay started", flush=True)
                checkpoint = checked_checkpoint(path, receipt, selected)
                result = replay(arm, checkpoint, receipt, store, device, pending)
                result["checkpoint_SHA256"] = checkpoint_hash
                result["training_config"] = safe_config(receipt["config"])
                result["recorded_selection_score"] = receipt[selected][SELECTION]
                write(pending / "metrics.json", result)
                pending.rename(destination)
            aggregate["results"].setdefault(arm, {})[selected] = result
            write_summary(output, aggregate)
            print(f"{arm} {selected} epoch {result['epoch']} complete", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run", action="store_true", required=True)
    parser.add_argument("--checkpoint-root", action="append", required=True, metavar="ARM=RUN_DIRECTORY")
    parser.add_argument("--checkpoint", action="append", choices=CHECKPOINTS, help="default: best and last")
    parser.add_argument("--prepared-root", type=Path, required=True)
    parser.add_argument("--output-root", type=Path, required=True, help="private child directory of local_evidence")
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--torch-threads", type=int, default=4)
    options = parser.parse_args()
    if options.torch_threads < 1:
        parser.error("--torch-threads must be positive")
    runs = {}
    for mapping in options.checkpoint_root:
        arm, separator, directory = mapping.partition("=")
        if arm in runs or arm not in ARMS or not separator or not directory:
            parser.error(f"specify distinct ARM=RUN_DIRECTORY values from {', '.join(ARMS)}")
        runs[arm] = Path(directory).resolve()
    run(options, runs)


if __name__ == "__main__":
    main()

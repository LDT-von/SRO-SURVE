"""Replay the matched BLCA fold-0 SlotSPE checkpoints with unavailable RNA."""

import argparse
from contextlib import redirect_stdout
import csv
import hashlib
import io
import json
from pathlib import Path
import sys
from types import SimpleNamespace

import torch
from sksurv.metrics import concordance_index_censored

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from research_models.common_private_synergy.components.losses import discrete_hazard_nll
from research_models.common_private_synergy.patient_pilot import private_path, sha
from research_models.common_private_synergy.patient_pilot_engine import fit_boundaries, label_times
from research_models.common_private_synergy.scaled.engine import _write_receipt as write_receipt
from research_models.sro_surv.reconstructed_slotspe import ReconstructedSlotSPE
from slotspe_proof.model import load_source

EVIDENCE = ROOT / "local_evidence"


def read_json(path):
    return json.loads(path.read_text(encoding="utf-8"))


def require(condition, message):
    if not condition:
        raise RuntimeError(message)


def labels(patients, ids):
    times = torch.tensor([patients[pid]["time"] for pid in ids], dtype=torch.float64)
    events = torch.tensor([patients[pid]["censor"] == 0 for pid in ids])
    return times, events


def validation_inputs(root, manifest, split_csv, reference):
    patients = manifest["patients"]
    with split_csv.open(encoding="utf-8-sig", newline="") as stream:
        rows = list(csv.DictReader(stream))
    split = {}
    for role in ("train", "val"):
        ids = [row[role].strip() for row in rows if row[role] and row[role].strip()]
        require(len(ids) == len(set(ids)), "Duplicate patient in original split.")
        split[role] = [pid for pid in ids if pid in patients]
        require(split[role] == manifest["folds"]["0"][role], "Prepared and original split order differ.")
    require(not set(split["train"]).intersection(split["val"]), "Training and validation overlap.")
    require({role: len(ids) for role, ids in split.items()} == reference["counts"],
            "Patient counts disagree with the original audit.")

    edges = fit_boundaries(*labels(patients, split["train"]), reference["args"]["n_classes"])
    require(edges.tolist() == reference["edges"], "Training-only time bins differ.")
    times, events = labels(patients, split["val"])
    patches, pathways = [], []
    fixed_bags_hash = hashlib.sha256()
    for pid in split["val"]:
        record = patients[pid]
        path = (root / record["cache_path"]).resolve()
        require(root in path.parents, "Cache path escapes the prepared directory.")
        require(sha(path) == record["cache_sha256"], "Validation cache does not match its hash.")
        item = torch.load(path, weights_only=True, map_location="cpu", mmap=True)
        require(item["patient_id"] == pid and len(item["patches"]) >= reference["patches"],
                "Validation cache identity or patch budget mismatch.")
        require([x.numel() for x in item["omics"]] == manifest["omic_sizes"],
                "Validation pathway dimensions differ from the manifest.")
        # The original audit draws a fixed patch sample from the SHA-256 of each patient ID.
        seed = int.from_bytes(hashlib.sha256(pid.encode()).digest()[:8], "little")
        generator = torch.Generator().manual_seed(seed)
        indices = torch.randperm(len(item["patches"]), generator=generator)[:reference["patches"]]
        bag = item["patches"][indices.sort().values].float().contiguous()
        fixed_bags_hash.update(bag.numpy().tobytes())
        patches.append(bag)
        pathways.append(item["omics"])
    return SimpleNamespace(
        patches=torch.stack(patches),
        pathways=[torch.stack(pathway).float() for pathway in zip(*pathways, strict=True)],
        times=times, events=events, completed=label_times(times, events, edges),
        fixed_bags_sha256=fixed_bags_hash.hexdigest(),
    )


@torch.inference_mode()
def collect_logits(data, device, batch_size, seed, predict, *, measured=False):
    results = {}
    with torch.random.fork_rng(devices=[device.index] if device.type == "cuda" else []):
        torch.manual_seed(seed)
        for start in range(0, len(data.times), batch_size):
            rows = slice(start, start + batch_size)
            patches = data.patches[rows].to(device)
            rna = [x[rows].to(device) for x in data.pathways] if measured else None
            for name, logits in predict(patches, rna).items():
                require(bool(torch.isfinite(logits).all()), "Nonfinite validation logits.")
                results.setdefault(name, []).append(logits.cpu())
    return {name: torch.cat(parts) for name, parts in results.items()}


def summarize(logits, data):
    risk = -(1 - logits.sigmoid()).cumprod(-1).sum(-1)
    return {
        "C_index": float(concordance_index_censored(
            data.events.numpy(), data.times.numpy(), risk.numpy(),
        )[0]),
        "NLL": discrete_hazard_nll(logits, data.completed, data.events).item(),
    }


def native_prediction(model, pathway_sizes, patches, rna, fill=0.0):
    if rna is None:
        # The original forward still runs the pathway encoders. Its range_init
        # reconstruction queries use only the batch size of that output.
        rna_input = [patches.new_full((len(patches), size), fill) for size in pathway_sizes]
    else:
        rna_input = rna
    kwargs = {f"x_omic{i}": v for i, v in enumerate(rna_input, 1)}
    with redirect_stdout(io.StringIO()):
        logits, _ = model(x_wsi=patches, omic_missing=rna is None, **kwargs)
    return {"logits": logits}


def current_missing(model, patches):
    output = model(patches)
    return {
        "reconstructed": output.logits,
        "pathology_only": output.pathology_logits,
        "unattenuated_reconstruction": output.unattenuated_missing_logits,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--reference", type=Path, default=(
        EVIDENCE / "native_slotspe_sro_round_placement_20261127/comparison.json"
    ))
    parser.add_argument("--prepared-root", type=Path, default=EVIDENCE / "blca_uni_demo_20261126/data")
    parser.add_argument("--native-source", type=Path)
    parser.add_argument("--native-checkpoint", type=Path)
    parser.add_argument("--split-csv", type=Path)
    parser.add_argument("--current-run", type=Path, default=(
        EVIDENCE / "reconstructed_slotspe_matched_blca_20261130"
    ))
    parser.add_argument("--output-root", type=Path, required=True)
    parser.add_argument("--device", default="cuda:0")
    args = parser.parse_args()

    torch.set_num_threads(3)
    device = torch.device(args.device)
    if device.type == "cuda" and device.index is None:
        device = torch.device("cuda", torch.cuda.current_device())
    output_root = private_path(args.output_root)
    require(not output_root.exists(), "Choose a fresh output directory.")
    reference = read_json(args.reference)
    current_receipt = read_json(args.current_run / "comparison.json")
    require(reference["status"] == current_receipt["status"] == "completed",
            "Evaluation requires two completed reference runs.")
    require(current_receipt["reference_SHA256"] == sha(args.reference),
            "Current run did not use this original audit reference.")
    for key in ("counts", "edges", "epochs", "patches", "batch_size"):
        require(current_receipt[key] == reference[key], f"Evaluation setting differs: {key}.")
    require(reference["counts"]["val"] == 71, "Expected the matched 71-patient validation cohort.")

    prepared = args.prepared_root.resolve()
    manifest_file = prepared / "prepared/manifest.json"
    manifest_hash = sha(manifest_file)
    require(manifest_hash == reference["prepared_manifest_sha256"]
            == current_receipt["prepared_manifest_SHA256"], "Prepared manifest hash differs.")
    original = args.native_source or Path(reference["source_root"])
    split_csv = args.split_csv or original / "dataset_csv/splits/5fold/blca/fold_0.csv"
    split_hash = sha(split_csv)
    require(split_hash == reference["split_sha256"] == current_receipt["split_SHA256"],
            "Fold 0 split hash differs.")

    source = load_source(ROOT / "third_party/SlotSPE")
    for name in source.source_hashes:
        require(sha(original / name) == reference["original_source_sha256"][name],
                f"Original source hash differs: {name}.")
        require((original / name).read_text(encoding="utf-8")
                == (source.source_root / name).read_text(encoding="utf-8"),
                f"Bundled source content differs from the original: {name}.")
    legacy_checkpoint = "self_reconstruction" not in current_receipt["model_config"]
    # Historical receipts can come from the local refactor, where some utilities
    # moved. Only known paths may differ. The native model hashes and the
    # historical WSI-only metrics must still reproduce.
    replay_code_changes = {}
    allowed_legacy_changes = {
        "research_models/sro_surv/reconstructed_slotspe.py",
        "scripts/run_reconstructed_slotspe.py",
        "slotspe_proof/model.py",
        "slotspe_proof/slot_diversity_losses.py",
    }
    moved_losses = "research_models/sro_surv/losses.py"
    for name, digest in current_receipt["code_SHA256"].items():
        replay_path = name
        if legacy_checkpoint and name == moved_losses:
            replay_path = "research_models/common_private_synergy/components/losses.py"
        actual = sha(ROOT / replay_path)
        if actual != digest or replay_path != name:
            require(legacy_checkpoint and (name in allowed_legacy_changes or name == moved_losses),
                    f"Current checkpoint source hash differs: {name}.")
            replay_code_changes[name] = {"training": digest, "replay": actual, "path": replay_path}

    manifest = read_json(manifest_file)
    model_args = reference["args"]
    sizes = manifest["omic_sizes"]
    require(model_args["rna_format"] == "Pathways" and model_args["omic_sizes"] == sizes
            and model_args["encoding_dim"] == manifest["encoding_dim"], "Original input shapes differ.")
    print("Verifying and loading the 71 matched validation bags.", flush=True)
    data = validation_inputs(prepared, manifest, split_csv, reference)
    native_record = reference["checkpoint_replays"]["slotspe"]
    native_checkpoint = args.native_checkpoint or Path(native_record["path"])
    native_hash = sha(native_checkpoint)
    require(native_record["exact_replay"] and native_hash == native_record["sha256"],
            "Original checkpoint hash differs.")
    native = source.SlotSPE(SimpleNamespace(**model_args)).to(device).eval()
    native.load_state_dict(torch.load(native_checkpoint, weights_only=True, map_location="cpu"))
    require(native.reconstruction_head_joint.query_gen.mode == "range_init",
            "Expected the native reconstruction queries to depend only on batch size.")
    seed = current_receipt["validation_seed"]
    batch_size = reference["batch_size"]

    def run(predict, *, measured=False):
        return collect_logits(data, device, batch_size, seed, predict, measured=measured)

    observed = run(lambda x, g: native_prediction(native, sizes, x, g), measured=True)["logits"]
    metrics = {"original_observed": summarize(observed, data)}
    expected = reference["arms"]["slotspe"][-1]
    require(abs(metrics["original_observed"]["C_index"] - expected["C_index"]) < 1e-9,
            "Original observed-RNA replay does not match the reference C-index.")
    print("Original observed-RNA reference reproduced. Running WSI-only branches.", flush=True)
    missing = run(lambda x, g: native_prediction(native, sizes, x, g))["logits"]
    alternate = run(lambda x, g: native_prediction(native, sizes, x, g, fill=1.0))["logits"]
    torch.testing.assert_close(missing, alternate, atol=0, rtol=0)
    metrics["original_wsi_reconstructed"] = summarize(missing, data)
    del native

    current_checkpoint = args.current_run / "last.pt"
    checkpoint = torch.load(current_checkpoint, weights_only=True, map_location="cpu")
    latest = current_receipt["results"][-1]
    require(latest["epoch"] == checkpoint["epoch"] == expected["epoch"] == reference["epochs"]
            and current_receipt["final_checkpoint_replay"]
            and latest["validation"] == checkpoint["evaluation"]
            and current_receipt["model_config"] == checkpoint["model_config"]
            and checkpoint["pathway_sizes"] == sizes
            and checkpoint["patch_dim"] == manifest["encoding_dim"],
            "Expected the matched final checkpoint of the current model.")
    model_config = {"self_reconstruction": False, **checkpoint["model_config"]}
    current = ReconstructedSlotSPE(checkpoint["patch_dim"], sizes, **model_config).to(device).eval()
    current.load_state_dict(checkpoint["state_dict"])
    for key, logits in run(lambda x, _: current_missing(current, x)).items():
        result = summarize(logits, data)
        require(all(abs(result[k] - latest["validation"][key][k]) < 1e-6 for k in result),
                f"Current WSI-only branch did not reproduce the historical simulation: {key}.")
        metrics["current_wsi_" + key] = result

    result = {
        "scope": reference["scope"], "counts": reference["counts"],
        "checkpoint_epoch": checkpoint["epoch"], "patches": reference["patches"],
        "batch_size": batch_size, "validation_seed": seed, "device": str(device),
        "train_only_event_bin_edges": reference["edges"],
        "prepared_manifest_SHA256": manifest_hash, "split_SHA256": split_hash,
        "fixed_validation_bags_SHA256": data.fixed_bags_sha256,
        "original_source_SHA256": {name: reference["original_source_sha256"][name]
                                   for name in source.source_hashes},
        "bundled_source_SHA256": source.source_hashes,
        "original_checkpoint_SHA256": native_hash, "current_checkpoint_SHA256": sha(current_checkpoint),
        "original_reference_SHA256": sha(args.reference),
        "current_reference_SHA256": sha(args.current_run / "comparison.json"),
        "current_replay_code_changes": replay_code_changes,
        "evaluation_script_SHA256": sha(Path(__file__)),
        "native_missing_placeholder_logits_bit_exact": True,
        "NLL_definition": "Common discrete hazard NLL over completed intervals for all rows.",
        "metrics": metrics,
    }
    output_root.mkdir(parents=True, exist_ok=False)
    write_receipt(output_root / "comparison.json", result)
    print(json.dumps(metrics, indent=2), flush=True)


if __name__ == "__main__":
    main()

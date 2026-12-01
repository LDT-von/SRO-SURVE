"""Run the two value-interval arms and replay the five matched BLCA arms."""

import argparse
import json
from pathlib import Path
import subprocess
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from research_models.common_private_synergy.patient_pilot import private_path, sha
from scripts.replay_blca_value_intervals import checked_checkpoint
from scripts.run_blca_slot_routing_suite import check_arm


HISTORICAL = ("A0", "A1", "B8")
NEW_ARMS = ("value_interval_read", "value_interval")
REFERENCE = ROOT / "evidence" / "blca_slot_routing_20261130" / "receipts"
HISTORICAL_MANIFEST = "5e7894222b55393f453852af11899e3e124a4c67f915795d19a92fdcfaed1a3d"


def load_json(path):
    return json.loads(path.read_text(encoding="utf-8"))


def verify_run(run, arm, reference):
    receipt = load_json(run / "receipt.json")
    check_arm(receipt, arm, HISTORICAL_MANIFEST)
    shared_keys = (
        "split_identity", "training_event_quantile_edges", "train_count", "validation_count",
        "initial_shared_parameter_SHA256",
    )
    for key in shared_keys:
        if receipt[key] != reference[key]:
            raise ValueError(f"{arm}: receipt field {key} differs from the published run")
    settings = (
        "pooling", "uniform_mass", "lr", "missing_loss_weight", "pathology_loss_weight",
        "reconstruction_loss_weight", "study", "endpoint", "splits_dir",
    )
    for key in settings:
        if receipt["config"][key] != reference["config"][key]:
            raise ValueError(f"{arm}: training setting {key} differs from the published run")
    best = min(
        receipt["epoch_logs"],
        key=lambda row: (
            row["validation"]["observed"]["NLL"] + 0.5 * row["validation"]["reconstructed"]["NLL"],
            row["epoch"],
        ),
    )
    if receipt["best"] != best or receipt["last"] != receipt["epoch_logs"][-1]:
        raise ValueError(f"{arm}: best/last do not match the selection rule")
    if arm in HISTORICAL:
        for key in ("best", "last", "model_config", "code_SHA256"):
            if receipt[key] != reference[key]:
                raise ValueError(f"{arm}: historical {key} differs from the published receipt")
    else:
        matched = {"match_native_slot_rng": True, "value_interval_gap": 0.05, "value_interval_scale": 1.0}
        if any(receipt["model_config"].get(key) != value for key, value in matched.items()):
            raise ValueError(f"{arm}: reader configuration differs from the matched experiment")
        for path, expected in receipt["code_SHA256"].items():
            if sha(ROOT / path) != expected:
                raise ValueError(f"{arm}: checkpoint was produced from different source: {path}")
    for name in ("best", "last"):
        checked_checkpoint(run / f"{name}.pt", receipt, name)


def train_arm(args, arm, run):
    if run.exists():
        return
    command = [
        sys.executable, "-X", "utf8", "-B", str(ROOT / "scripts/run_reconstructed_slotspe.py"),
        "--run", "--experiment-arm", arm, "--feature-encoder", "uni",
        "--prepared-root", str(args.prepared_root.resolve()), "--output-root", str(run),
        "--fold", "0", "--epochs", "30", "--seed", "3", "--patches", "4096",
        "--batch-size", "8", "--device", args.device, "--torch-threads", str(args.torch_threads),
    ]
    print(f"{arm}: starting 30 epochs", flush=True)
    subprocess.run(command, cwd=ROOT, check=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=("check", "train", "replay", "all"))
    parser.add_argument("--prepared-root", required=True, type=Path)
    parser.add_argument("--historical-root", required=True, type=Path)
    parser.add_argument("--output-root", required=True, type=Path)
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--torch-threads", default=8, type=int)
    args = parser.parse_args()
    if args.torch_threads < 1:
        parser.error("--torch-threads must be positive")

    manifest = args.prepared_root / "prepared" / "manifest.json"
    if not manifest.is_file():
        parser.error(f"prepared manifest is missing: {manifest}")
    actual_hash = sha(manifest)
    if actual_hash != HISTORICAL_MANIFEST:
        parser.error(f"prepared manifest SHA256 is {actual_hash}; published BLCA UNI requires {HISTORICAL_MANIFEST}")
    out = private_path(args.output_root)
    references = {arm: load_json(REFERENCE / f"{arm}_receipt.json") for arm in HISTORICAL}
    runs = {arm: args.historical_root.resolve() / arm for arm in HISTORICAL}
    for arm, run in runs.items():
        verify_run(run, arm, references[arm])
    print("Original UNI fold 0 cache and six historical checkpoints verified.", flush=True)
    if args.mode == "check":
        return

    for arm in NEW_ARMS:
        run = out / arm
        if args.mode in ("train", "all"):
            train_arm(args, arm, run)
        verify_run(run, arm, references["A0"])
        runs[arm] = run
        print(f"{arm}: best and epoch-30 checkpoints verified", flush=True)
    if args.mode in ("replay", "all"):
        command = [
            sys.executable, "-X", "utf8", "-B", str(ROOT / "scripts/replay_blca_value_intervals.py"),
            "--run", "--prepared-root", str(args.prepared_root.resolve()),
            "--output-root", str(out / "replay"),
            "--device", args.device, "--torch-threads", str(args.torch_threads),
        ]
        for arm, run in runs.items():
            command.extend(("--checkpoint-root", f"{arm}={run}"))
        subprocess.run(command, cwd=ROOT, check=True)


if __name__ == "__main__":
    main()

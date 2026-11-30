"""Publish the reconstruction arm comparison and verify the published bytes."""

import hashlib
import json
import shutil
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "evidence/reconstruction_arms_20261130"

ARMS = {
    "three_reconstruction": ROOT / "local_evidence/recon_three_30ep",
    "cross_only": ROOT / "local_evidence/recon_cross_only_30ep",
}
EPOCH = 30


def sha256(path):
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "receipts").mkdir(exist_ok=True)

    receipts = {
        name: json.loads((path / "receipt.json").read_text(encoding="utf-8"))
        for name, path in ARMS.items()
    }
    for name, receipt in receipts.items():
        if receipt.get("status") != "complete" or receipt["last"]["epoch"] != EPOCH:
            raise RuntimeError(f"{name} did not complete {EPOCH} epochs")

    three = receipts["three_reconstruction"]
    cross = receipts["cross_only"]

    report = {
        "schema": "sro_surv_reconstruction_arm_comparison_v1",
        "recorded_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "scope": "BLCA DSS fold 0 development validation, paired and simulated-missing RNA",
        "checkpoint_epoch": EPOCH,
        "seed": three["config"]["seed"],
        "batch_size": three["config"]["batch_size"],
        "patch_budget": three["config"]["patches"],
        "prepared_manifest_SHA256": three["prepared_manifest_SHA256"],
        "split_identity_SHA256": three["split_identity"]["identity_sha256"],
        "code_SHA256": three["code_SHA256"],
        "train_count": three["train_count"],
        "validation_count": three["validation_count"],
        "arms": {
            "three_reconstruction": {
                "self_reconstruction": True,
                "model_parameters": three["model_parameters"],
                "config": three["config"],
                "model_config": three["model_config"],
            },
            "cross_only": {
                "self_reconstruction": False,
                "model_parameters": cross["model_parameters"],
                "config": cross["config"],
                "model_config": cross["model_config"],
            },
        },
        "only_differences_between_arms": [
            "self_reconstruction (True vs False)",
            "device (cuda:0 vs cuda:1)",
        ],
        "validation_at_final_epoch": {
            name: receipt["epoch_logs"][EPOCH - 1]["validation"]
            for name, receipt in receipts.items()
        },
        "train_losses_at_final_epoch": {
            name: receipt["epoch_logs"][EPOCH - 1]["train"]
            for name, receipt in receipts.items()
        },
        "best_selection_score": {
            name: receipt["best"] for name, receipt in receipts.items()
        },
        "epoch_logs": {
            name: receipt["epoch_logs"] for name, receipt in receipts.items()
        },
    }
    (OUT / "reconstruction_arm_comparison.json").write_text(
        json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )

    for name in ARMS:
        shutil.copyfile(
            ARMS[name] / "receipt.json", OUT / "receipts" / f"{name}_receipt.json"
        )

    manifest = {}
    for path in sorted(OUT.rglob("*")):
        if path.is_file():
            manifest[path.relative_to(OUT).as_posix()] = {
                "bytes": path.stat().st_size,
                "sha256": sha256(path),
            }
    (OUT / "manifest.json").write_text(
        json.dumps(manifest, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    print(json.dumps({"published": str(OUT), "files": len(manifest)}, indent=2))


if __name__ == "__main__":
    main()

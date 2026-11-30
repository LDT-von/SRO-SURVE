"""Publish the five-fold slot reading redundancy diagnostics.

Copies the replay results into a published evidence directory, checks the
replayed validation scores against the run receipts, and writes a manifest.
"""

import hashlib
import json
import shutil
import statistics
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "evidence/slot_reading_redundancy_20261130"

FOLD_RUNS = {
    0: ROOT / "local_evidence/recon_three_30ep",
    1: ROOT / "local_evidence/recon_three_fold1_30ep",
    2: ROOT / "local_evidence/recon_three_fold2_30ep",
    3: ROOT / "local_evidence/recon_three_fold3_30ep",
    4: ROOT / "local_evidence/recon_three_fold4_30ep",
}
DIAGNOSTICS = ROOT / "local_evidence/fivefold_slot_reading_diagnostics.json"
COVERAGE = ROOT / "local_evidence/fivefold_pathology_read_coverage.json"
VIEWS = ("observed", "reconstructed", "pathology_only", "unattenuated_reconstruction")
MODALITIES = ("pathology", "omics")
BASES = ("best.pt", "last.pt")


def sha256(path):
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def check_scores(records):
    """Confirm every replayed validation score equals the receipt value."""
    checks = []
    for record in records:
        fold = record["fold"]
        receipt = json.loads(
            (FOLD_RUNS[fold] / "receipt.json").read_text(encoding="utf-8")
        )
        key = "best" if record["checkpoint"] == "best.pt" else "last"
        reference = receipt[key]["validation"]
        for view in VIEWS:
            for metric in ("NLL", "C_index"):
                replayed = record["validation_metrics"][view][metric]
                expected = reference[view][metric]
                if abs(replayed - expected) > 1e-9:
                    raise RuntimeError(
                        f"fold {fold} {record['checkpoint']} {view} {metric} "
                        f"replayed {replayed} != receipt {expected}"
                    )
        checks.append(
            {
                "fold": fold,
                "checkpoint": record["checkpoint"],
                "checkpoint_epoch": record["checkpoint_epoch"],
                "receipt_epoch": receipt[key]["epoch"],
                "views_verified": list(VIEWS),
                "metrics_verified": ["NLL", "C_index"],
                "tolerance": 1e-9,
            }
        )
    return checks


def summarise(records):
    """Per-modality, per-basis aggregates over the five folds."""
    report = {}
    for basis in BASES:
        rows = [r for r in records if r["checkpoint"] == basis]
        entry = {"folds": sorted(r["fold"] for r in rows)}
        for modality in MODALITIES:
            per_round = {}
            for step in range(1, 11):
                values = [
                    r[f"{modality}_read"][str(step)]["mean_pair_BC"] for r in rows
                ]
                saturated = [
                    r[f"{modality}_read"][str(step)]["saturated_pair_fraction"]
                    for r in rows
                ]
                per_round[str(step)] = {
                    "mean_pair_BC_per_fold": values,
                    "mean_pair_BC_mean": statistics.mean(values),
                    "saturated_pair_fraction_per_fold": saturated,
                    "saturated_pair_fraction_mean": statistics.mean(saturated),
                }
            slot_keys = ("mean_pair_cosine", "across_patient_std_rms")
            slots = {}
            for key in slot_keys:
                values = [r[f"{modality}_slots"][key] for r in rows]
                slots[key] = {
                    "per_fold": values,
                    "mean": statistics.mean(values),
                    "min": min(values),
                    "max": max(values),
                }
            round10 = {
                "saturated_pair_fraction_per_fold": [
                    r[f"{modality}_read"]["10"]["saturated_pair_fraction"] for r in rows
                ],
                "slots_saturated_against_any_per_fold": [
                    r[f"{modality}_read"]["10"]["slots_saturated_against_any"]
                    for r in rows
                ],
                "slots_saturated_against_all_per_fold": [
                    r[f"{modality}_read"]["10"]["slots_saturated_against_all"]
                    for r in rows
                ],
                "slots_isolated_per_fold": [
                    r[f"{modality}_read"]["10"]["slots_isolated"] for r in rows
                ],
            }
            entry[modality] = {
                "read_BC_by_round": per_round,
                "round10_saturation": round10,
                "slot_geometry": slots,
            }
        entry["validation"] = {
            view: {
                "C_index_per_fold": [
                    r["validation_metrics"][view]["C_index"] for r in rows
                ],
                "NLL_per_fold": [
                    r["validation_metrics"][view]["NLL"] for r in rows
                ],
            }
            for view in VIEWS
        }
        report[basis] = entry
    return report


def main():
    records = json.loads(DIAGNOSTICS.read_text(encoding="utf-8"))
    coverage = json.loads(COVERAGE.read_text(encoding="utf-8"))
    checks = check_scores(records)

    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "receipts").mkdir(exist_ok=True)

    report = {
        "schema": "sro_surv_slot_reading_redundancy_v1",
        "recorded_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "scope": "BLCA DSS five-fold development validation, slot reading "
                 "redundancy on the validation split",
        "study": "blca",
        "endpoint": "survival_months_dss",
        "folds": sorted(r["fold"] for r in records),
        "checkpoints": list(BASES),
        "checkpoint_epoch_per_fold": {
            f"{r['checkpoint']}:fold{r['fold']}": r["checkpoint_epoch"]
            for r in records
        },
        "prepared_manifest_SHA256_by_fold": {
            str(f): json.loads(
                (FOLD_RUNS[f] / "receipt.json").read_text(encoding="utf-8")
            )["prepared_manifest_SHA256"]
            for f in sorted(FOLD_RUNS)
        },
        "replay_consistency": checks,
        "replay_consistency_all_match": True,
        "diagnostics": summarise(records),
        "pathology_read_coverage": coverage,
    }
    (OUT / "slot_reading_diagnostics.json").write_text(
        json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )

    for fold, path in FOLD_RUNS.items():
        shutil.copyfile(
            path / "receipt.json", OUT / "receipts" / f"fold{fold}_receipt.json"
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

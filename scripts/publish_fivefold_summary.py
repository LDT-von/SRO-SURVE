"""Publish the five-fold three-reconstruction summary."""

import hashlib
import json
import shutil
import statistics
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "evidence/reconstruction_fivefold_20261130"

FOLD_RUNS = {
    0: ROOT / "local_evidence/recon_three_30ep",
    1: ROOT / "local_evidence/recon_three_fold1_30ep",
    2: ROOT / "local_evidence/recon_three_fold2_30ep",
    3: ROOT / "local_evidence/recon_three_fold3_30ep",
    4: ROOT / "local_evidence/recon_three_fold4_30ep",
}
VIEWS = ("observed", "reconstructed", "pathology_only", "unattenuated_reconstruction")


def sha256(path):
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def aggregate(receipts, pick):
    rows = {}
    for view in VIEWS:
        c = [pick(receipts[f])[view]["C_index"] for f in sorted(receipts)]
        n = [pick(receipts[f])[view]["NLL"] for f in sorted(receipts)]
        rows[view] = {
            "C_index_mean": statistics.mean(c),
            "C_index_stdev": statistics.stdev(c),
            "C_index_per_fold": c,
            "NLL_mean": statistics.mean(n),
            "NLL_stdev": statistics.stdev(n),
            "NLL_per_fold": n,
        }
    scores = [pick(receipts[f]) for f in sorted(receipts)]
    return rows


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "receipts").mkdir(exist_ok=True)

    receipts = {}
    for fold, path in FOLD_RUNS.items():
        receipt = json.loads((path / "receipt.json").read_text(encoding="utf-8"))
        if receipt.get("status") != "complete" or receipt["last"]["epoch"] != 30:
            raise RuntimeError(f"fold {fold} is not a complete 30-epoch run")
        receipts[fold] = receipt

    def best_view(receipt):
        return receipt["best"]["validation"]

    def final_view(receipt):
        return receipt["epoch_logs"][-1]["validation"]

    def best_score(receipt):
        return receipt["best"]["observed_plus_weighted_missing_validation_NLL"]

    def final_score(receipt):
        return receipt["epoch_logs"][-1]["observed_plus_weighted_missing_validation_NLL"]

    def summarise(pick_view, pick_score):
        views = {}
        for view in VIEWS:
            c = [pick_view(receipts[f])[view]["C_index"] for f in sorted(receipts)]
            n = [pick_view(receipts[f])[view]["NLL"] for f in sorted(receipts)]
            views[view] = {
                "C_index_mean": statistics.mean(c),
                "C_index_stdev": statistics.stdev(c),
                "C_index_per_fold": c,
                "NLL_mean": statistics.mean(n),
                "NLL_stdev": statistics.stdev(n),
                "NLL_per_fold": n,
            }
        scores = [pick_score(receipts[f]) for f in sorted(receipts)]
        views["selection_score"] = {
            "mean": statistics.mean(scores),
            "stdev": statistics.stdev(scores),
            "per_fold": scores,
        }
        return views

    report = {
        "schema": "sro_surv_fivefold_three_reconstruction_v1",
        "recorded_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "scope": "BLCA DSS five-fold development validation, paired and simulated-missing RNA",
        "study": "blca",
        "endpoint": "survival_months_dss",
        "splits_dir": "5fold_uni2h",
        "seed": receipts[0]["config"]["seed"],
        "batch_size": receipts[0]["config"]["batch_size"],
        "patch_budget": receipts[0]["config"]["patches"],
        "epochs": 30,
        "folds": sorted(receipts),
        "self_reconstruction": True,
        "model": "ReconstructedSlotSPE with pathology self-reconstruction, "
                 "omics self-reconstruction and WSI-to-omics reconstruction",
        "prepared_manifest_SHA256_by_fold": {
            str(f): receipts[f]["prepared_manifest_SHA256"] for f in sorted(receipts)
        },
        "split_identity_SHA256_by_fold": {
            str(f): receipts[f]["split_identity"]["identity_sha256"] for f in sorted(receipts)
        },
        "code_SHA256": receipts[1]["code_SHA256"],
        "train_count_per_fold": {str(f): receipts[f]["train_count"] for f in sorted(receipts)},
        "validation_count_per_fold": {str(f): receipts[f]["validation_count"] for f in sorted(receipts)},
        "best_epoch_per_fold": {str(f): receipts[f]["best"]["epoch"] for f in sorted(receipts)},
        "primary_best_checkpoint": summarise(best_view, best_score),
        "secondary_final_epoch_30": summarise(final_view, final_score),
        "epoch_logs": {
            str(f): receipts[f]["epoch_logs"] for f in sorted(receipts)
        },
    }
    (OUT / "fivefold_summary.json").write_text(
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

"""Show per-epoch validation scores for the three-reconstruction folds."""

import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
FOLD_RUNS = {
    0: ROOT / "local_evidence/recon_three_30ep",
    1: ROOT / "local_evidence/recon_three_fold1_30ep",
    2: ROOT / "local_evidence/recon_three_fold2_30ep",
    3: ROOT / "local_evidence/recon_three_fold3_30ep",
    4: ROOT / "local_evidence/recon_three_fold4_30ep",
}


def load(fold):
    path = FOLD_RUNS[fold] / "receipt.json"
    if not path.is_file():
        return None
    return json.loads(path.read_text(encoding="utf-8"))


def main():
    receipts = {f: load(f) for f in FOLD_RUNS}
    available = {f: r for f, r in receipts.items() if r}
    print("folds with receipts:", sorted(available))

    for fold, receipt in sorted(available.items()):
        logs = receipt["epoch_logs"]
        print(f"\n=== fold {fold}  ({len(logs)} epochs, status {receipt['status']}) ===")
        print(
            f"{'ep':>3} {'obs_C':>8} {'recon_C':>8} {'path_C':>8} "
            f"{'obs_NLL':>8} {'recon_NLL':>8} {'path_NLL':>8} {'score':>8}"
        )
        for entry in logs:
            v = entry["validation"]
            obs, rec, path = v["observed"], v["reconstructed"], v["pathology_only"]
            print(
                f"{entry['epoch']:>3} {obs['C_index']:>8.4f} {rec['C_index']:>8.4f} "
                f"{path['C_index']:>8.4f} {obs['NLL']:>8.4f} {rec['NLL']:>8.4f} "
                f"{path['NLL']:>8.4f} "
                f"{entry['observed_plus_weighted_missing_validation_NLL']:>8.4f}"
            )
        best = receipt["best"]
        print(
            f"  best epoch {best['epoch']}: score="
            f"{best['observed_plus_weighted_missing_validation_NLL']:.4f} "
            f"obs_C={best['validation']['observed']['C_index']:.4f} "
            f"recon_C={best['validation']['reconstructed']['C_index']:.4f} "
            f"path_C={best['validation']['pathology_only']['C_index']:.4f}"
        )


if __name__ == "__main__":
    main()

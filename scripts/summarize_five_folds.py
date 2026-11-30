"""Summarise the five-fold three-reconstruction runs."""

import json
import statistics
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
FOLD_RUNS = {
    0: ROOT / "local_evidence/recon_three_30ep",
    1: ROOT / "local_evidence/recon_three_fold1_30ep",
    2: ROOT / "local_evidence/recon_three_fold2_30ep",
    3: ROOT / "local_evidence/recon_three_fold3_30ep",
    4: ROOT / "local_evidence/recon_three_fold4_30ep",
}
VIEWS = ("observed", "reconstructed", "pathology_only", "unattenuated_reconstruction")


def main():
    receipts = {}
    for fold, path in FOLD_RUNS.items():
        receipt = json.loads((path / "receipt.json").read_text(encoding="utf-8"))
        if receipt.get("status") != "complete" or receipt["last"]["epoch"] != 30:
            raise RuntimeError(f"fold {fold} is not a complete 30-epoch run")
        receipts[fold] = receipt

    print(f"All {len(receipts)} folds complete at epoch 30.\n")

    # Best-checkpoint table.
    print("Per-fold best checkpoint (selected by observed NLL + 0.5 x reconstructed NLL)")
    header = f"{'fold':>5} {'best_ep':>8} {'score':>9}"
    for view in VIEWS:
        header += f" {view[:5] + '_C':>10} {view[:5] + '_NLL':>10}"
    print(header)
    for fold, receipt in sorted(receipts.items()):
        best = receipt["best"]
        row = f"{fold:>5} {best['epoch']:>8} {best['observed_plus_weighted_missing_validation_NLL']:>9.4f}"
        for view in VIEWS:
            row += f" {best['validation'][view]['C_index']:>10.4f}"
            row += f" {best['validation'][view]['NLL']:>10.4f}"
        print(row)

    print("\nFold means and standard deviations at the best checkpoints")
    for view in VIEWS:
        c = [receipts[f]["best"]["validation"][view]["C_index"] for f in sorted(receipts)]
        n = [receipts[f]["best"]["validation"][view]["NLL"] for f in sorted(receipts)]
        print(
            f"  {view:28} C={statistics.mean(c):.4f} +/- {statistics.stdev(c):.4f}   "
            f"NLL={statistics.mean(n):.4f} +/- {statistics.stdev(n):.4f}"
        )
    scores = [
        receipts[f]["best"]["observed_plus_weighted_missing_validation_NLL"]
        for f in sorted(receipts)
    ]
    print(
        f"  {'selection_score':28}    {statistics.mean(scores):.4f} +/- "
        f"{statistics.stdev(scores):.4f}"
    )

    # Fixed-budget table.
    print("\nPer-fold final epoch 30 (fixed 30-epoch budget)")
    header = f"{'fold':>5} {'score':>9}"
    for view in VIEWS:
        header += f" {view[:5] + '_C':>10} {view[:5] + '_NLL':>10}"
    print(header)
    for fold, receipt in sorted(receipts.items()):
        entry = receipt["epoch_logs"][-1]
        row = f"{fold:>5} {entry['observed_plus_weighted_missing_validation_NLL']:>9.4f}"
        for view in VIEWS:
            row += f" {entry['validation'][view]['C_index']:>10.4f}"
            row += f" {entry['validation'][view]['NLL']:>10.4f}"
        print(row)

    print("\nFold means and standard deviations at epoch 30")
    for view in VIEWS:
        c = [receipts[f]["epoch_logs"][-1]["validation"][view]["C_index"] for f in sorted(receipts)]
        n = [receipts[f]["epoch_logs"][-1]["validation"][view]["NLL"] for f in sorted(receipts)]
        print(
            f"  {view:28} C={statistics.mean(c):.4f} +/- {statistics.stdev(c):.4f}   "
            f"NLL={statistics.mean(n):.4f} +/- {statistics.stdev(n):.4f}"
        )
    scores = [
        receipts[f]["epoch_logs"][-1]["observed_plus_weighted_missing_validation_NLL"]
        for f in sorted(receipts)
    ]
    print(
        f"  {'selection_score':28}    {statistics.mean(scores):.4f} +/- "
        f"{statistics.stdev(scores):.4f}"
    )

    print("\nBest epoch per fold")
    for fold, receipt in sorted(receipts.items()):
        print(f"  fold {fold}: epoch {receipt['best']['epoch']}")


if __name__ == "__main__":
    main()

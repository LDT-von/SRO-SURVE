"""Compare the three-reconstruction arm with the cross-reconstruction-only arm."""

import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
ARMS = {
    "three_reconstruction": ROOT / "local_evidence/recon_three_30ep",
    "cross_only": ROOT / "local_evidence/recon_cross_only_30ep",
}
EPOCH = 30


def load(name):
    receipt = json.loads((ARMS[name] / "receipt.json").read_text(encoding="utf-8"))
    return receipt


def main():
    receipts = {name: load(name) for name in ARMS}
    for name, receipt in receipts.items():
        status = receipt.get("status")
        epochs = len(receipt["epoch_logs"])
        last = receipt["last"]["epoch"]
        print(f"{name}: status={status} epoch_logs={epochs} last_epoch={last}")

    print(f"\nValidation at epoch {EPOCH}")
    header = f"{'Metric':34} {'Three recon':>14} {'Cross only':>14} {'Delta':>12}"
    print(header)
    print("-" * len(header))
    for key in ("observed", "reconstructed", "pathology_only", "unattenuated_reconstruction"):
        for metric in ("C_index", "NLL"):
            a = receipts["three_reconstruction"]["epoch_logs"][EPOCH - 1]["validation"][key][metric]
            b = receipts["cross_only"]["epoch_logs"][EPOCH - 1]["validation"][key][metric]
            delta = None if a is None or b is None else b - a
            print(f"{key + '.' + metric:34} {a:>14.6f} {b:>14.6f} {delta:>12.6f}")

    print("\nTrain losses at epoch %d" % EPOCH)
    for key in (
        "observed_NLL", "missing_NLL", "pathology_NLL", "MSE",
        "wsi_to_omics_MSE", "pathology_self_cosine_loss", "omics_self_MSE",
        "reconstruction_loss", "SRO",
    ):
        a = receipts["three_reconstruction"]["epoch_logs"][EPOCH - 1]["train"].get(key)
        b = receipts["cross_only"]["epoch_logs"][EPOCH - 1]["train"].get(key)
        if a is None and b is None:
            continue
        left = "n/a" if a is None else f"{a:.6f}"
        right = "n/a" if b is None else f"{b:.6f}"
        print(f"{key:34} {left:>14} {right:>14}")

    print("\nBest selection score per arm")
    for name, receipt in receipts.items():
        best = receipt["best"]
        print(f"{name}: epoch={best['epoch']} score={best['observed_plus_weighted_missing_validation_NLL']:.6f}")

    print("\nEpoch-by-epoch observed / reconstructed C-index")
    for name, receipt in receipts.items():
        print(f"\n{name}")
        print(f"{'ep':>3} {'obs_C':>9} {'recon_C':>9} {'obs_NLL':>9} {'recon_NLL':>9} {'score':>9}")
        for entry in receipt["epoch_logs"]:
            v = entry["validation"]
            obs, rec = v["observed"], v["reconstructed"]
            print(
                f"{entry['epoch']:>3} {obs['C_index']:>9.4f} {rec['C_index']:>9.4f} "
                f"{obs['NLL']:>9.4f} {rec['NLL']:>9.4f} "
                f"{entry['observed_plus_weighted_missing_validation_NLL']:>9.4f}"
            )


if __name__ == "__main__":
    main()

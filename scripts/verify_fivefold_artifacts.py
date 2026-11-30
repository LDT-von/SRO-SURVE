"""Verify the prepared caches and checkpoints used by the five-fold runs."""

import hashlib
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
# fold 0 trained against the fold-0-only cache; folds 1-4 against the five-fold cache.
EXPECTED_CACHE = {0: "blca_f0_prepared", 1: "blca_5fold_prepared", 2: "blca_5fold_prepared",
                  3: "blca_5fold_prepared", 4: "blca_5fold_prepared"}


def sha256(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def main():
    for fold, run in FOLD_RUNS.items():
        receipt = json.loads((run / "receipt.json").read_text(encoding="utf-8"))
        cache_name = EXPECTED_CACHE[fold]
        cache = ROOT / "local_evidence" / cache_name
        manifest_path = cache / "prepared/manifest.json"
        manifest_hash = sha256(manifest_path)
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))

        print(f"--- fold {fold}  run={run.name}  cache={cache_name}")
        print(f"    receipt prepared_manifest_SHA256 = {receipt['prepared_manifest_SHA256']}")
        print(f"    on-disk manifest sha256          = {manifest_hash}")
        print(f"    match: {receipt['prepared_manifest_SHA256'] == manifest_hash}")
        print(f"    receipt split_identity           = {receipt['split_identity']['identity_sha256']}")
        print(f"    cache folds                      = {sorted(manifest['folds'])}")
        row = manifest["folds"][str(fold)]
        print(f"    fold {fold} counts = {row['counts']}")
        print(f"    train/val patients               = "
              f"{receipt['train_count']}/{receipt['validation_count']}")

        # Checkpoint integrity against the receipt.
        for name in ("best.pt", "last.pt"):
            path = run / name
            print(f"    {name}: bytes={path.stat().st_size} sha256={sha256(path)[:16]}...")


if __name__ == "__main__":
    main()

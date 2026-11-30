"""Prepare the BLCA DSS fold set from separate data paths, caching each patient once."""

import argparse
import json
import shutil
import sys
from pathlib import Path

sys.dont_write_bytecode = True
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from research_models.common_private_synergy.patient_pilot import (
    ROOT,
    private_path,
    sha,
    write,
)
from research_models.common_private_synergy.pilot_split import prepare
from slotspe_proof.patient import _config


SPLIT_DIR = "5fold_uni2h"
STUDY = "blca"
CLINICAL = Path("clinical/all/blca.csv")
RNA = Path("raw_rna_data_inter/blca_rna_inter.csv")
SIGNATURE = Path("signatures/combine_signatures.csv")
EXPECTED_PATHWAYS = 329


def split_relative(fold):
    return Path("splits") / SPLIT_DIR / STUDY / f"fold_{fold}.csv"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--clinical-csv", type=Path, required=True)
    parser.add_argument("--rna-csv", type=Path, required=True)
    parser.add_argument("--signature-csv", type=Path, required=True)
    parser.add_argument("--split-dir", type=Path, required=True,
                        help=f"directory holding fold_N.csv files for {STUDY}")
    parser.add_argument("--folds", type=int, nargs="+", default=[0, 1, 2, 3, 4])
    parser.add_argument("--features-root", type=Path, required=True)
    parser.add_argument("--prepare", action="store_true")
    parser.add_argument("--output-root", type=Path)
    args = parser.parse_args()
    if args.prepare != (args.output_root is not None):
        parser.error("--prepare and --output-root are required together")
    if len(set(args.folds)) != len(args.folds) or any(f < 0 for f in args.folds):
        parser.error("--folds must be distinct nonnegative integers")

    inputs = {
        CLINICAL: args.clinical_csv.resolve(),
        RNA: args.rna_csv.resolve(),
        SIGNATURE: args.signature_csv.resolve(),
    }
    for fold in args.folds:
        source = (args.split_dir.resolve() / f"fold_{fold}.csv")
        if not source.is_file():
            raise FileNotFoundError(f"Required split CSV is absent: {source}")
        inputs[split_relative(fold)] = source

    features = args.features_root.resolve()
    if not features.is_dir():
        raise FileNotFoundError(f"UNI2-h feature directory is absent: {features}")
    if not any(p.suffix in {".pt", ".h5"} and p.is_file() for p in features.iterdir()):
        raise ValueError(f"No per-slide feature files in {features}")

    if not args.prepare:
        print(json.dumps({
            "status": "input_layout_checked",
            "features_root": str(features),
            "folds": args.folds,
        }, indent=2))
        return

    out = private_path(args.output_root)
    out.mkdir(parents=True)
    metadata = out / "metadata"
    copies = {}
    for relative, source in inputs.items():
        target = metadata / relative
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(source, target)
        checksum = sha(target)
        if sha(source) != checksum:
            raise RuntimeError(f"CSV changed during staging: {source}")
        copies[relative.as_posix()] = {"source_path": str(source), "sha256": checksum}
    write(out / "metadata_sources.json", copies)

    config = _config({
        "source_root": str(ROOT / "third_party/SlotSPE"),
        "metadata_root": str(metadata),
        "features_root": str(features),
        "study": STUDY,
        "label_col": "survival_months_dss",
        "signature": "combine",
        "splits_dir": SPLIT_DIR,
        "folds": args.folds,
        "seeds": [3],
    })
    write(out / "resolved_config.json", config)
    manifest = prepare(config, out)
    pathways = len(manifest["omic_sizes"])
    if pathways != EXPECTED_PATHWAYS:
        raise ValueError(
            f"Expected {EXPECTED_PATHWAYS} pathways after RNA/signature matching; found {pathways}"
        )
    print(json.dumps({
        "status": "prepared",
        "prepared_root": str(out),
        "folds": args.folds,
        "pathways": pathways,
        "encoding_dim": manifest["encoding_dim"],
        "cached_patients": len(manifest["patients"]),
        "per_fold_counts": manifest["counts"]["per_fold"],
    }, indent=2))


if __name__ == "__main__":
    main()

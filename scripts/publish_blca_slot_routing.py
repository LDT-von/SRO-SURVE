"""Publish the 16-arm BLCA slot routing results as an evidence directory.

Reads the suite summary produced by scripts/run_blca_slot_routing_suite.py in
its "summarize" mode and writes a reviewable evidence directory: a main table
over the sixteen arms, the full per-arm receipt and diagnostics, and a file
manifest with SHA-256 digests.

Patient data, feature caches and checkpoints stay in local_evidence/ and are
never copied here.
"""

import hashlib
import json
import shutil
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "evidence/blca_slot_routing_20261130"
SUMMARY = ROOT / "local_evidence/blca_slot_routing_uni_f0_summary.json"
SUITE = ROOT / "local_evidence/blca_slot_routing_uni_f0"

ARM_LABELS = {
    "A0": "original competitive pathology slots",
    "A1": "current SRO on both modalities",
    "A2": "slot representation de-duplication",
    "A3": "within-patient patch anchor prior",
    "B0": "global mean at all eight slot positions",
    "B1": "one global slot plus seven competitive slots",
    "B2": "global slot plus permuted random masks",
    "B3": "GENESIS-V2 soft coverage masks",
    "B4": "serial slot reading",
    "B5": "Houba serial reading with residual evidence",
    "B6": "Sinkhorn transport read weights",
    "B7": "MESH entropic transport read weights",
    "B8": "MMP morphological prototypes",
    "B9": "PIBD prototype matching with survival scores",
    "B10": "DP-VIB survival latent prototypes",
    "B11": "additive local slot residual readout",
}
BASES = ("best", "last")


def sha256(path):
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def number(value, digits=4):
    return "—" if value is None else f"{value:.{digits}f}"


def round10(entry, arm):
    """Round-10 reading statistics of one replayed checkpoint."""
    rounds = entry["pathology"]["rounds"]
    row = rounds.get("10", {})
    return {
        "saturated_pair_fraction": row.get("saturated_pair_fraction"),
        "mean_pair_BC": row.get("mean_pair_BC"),
        "BC_evaluable_patients": row.get("BC_evaluable_patients"),
        "patients": row.get("patients"),
        "single_patch_patients": row.get("single_patch_patients"),
        "mean_active_slots": row.get("mean_active_slots"),
        "slot_pair_cosine": entry["pathology"]["slot_geometry"]["mean_pair_cosine"],
        "slot_pair_cosine_median": entry["pathology"]["slot_geometry"]["median_pair_cosine"],
        "slot_across_patient_std_rms": entry["pathology"]["slot_geometry"]["across_patient_std_rms"],
    }


def intervention_rows(entry, arm):
    """Slot-replacement replay deltas for one checkpoint."""
    out = {}
    for name, block in entry["interventions"].items():
        out[name] = {
            "metrics": block["metrics"],
            "logit_delta": block["logit_delta"],
            "metric_delta": block["metric_delta"],
        }
    return out


def arm_rows(data):
    rows = []
    for entry in data["arms"]:
        arm = entry["arm"]
        best = entry["best"]
        last = entry["last"]
        logs = entry["epoch_logs"]
        peak_observed = max(logs, key=lambda e: e["validation"]["observed"]["C_index"])
        peak_pathology = max(logs, key=lambda e: e["validation"]["pathology_only"]["C_index"])
        rows.append({
            "arm": arm,
            "label": ARM_LABELS.get(arm, ""),
            "best_epoch": best["epoch"],
            "last_epoch": last["epoch"],
            "best": {
                "pathology_only_C_index": best["metrics"]["pathology_only"]["C_index"],
                "observed_C_index": best["metrics"]["observed"]["C_index"],
                "reconstructed_C_index": best["metrics"]["reconstructed"]["C_index"],
                "pathology_only_NLL": best["metrics"]["pathology_only"]["NLL"],
                "observed_NLL": best["metrics"]["observed"]["NLL"],
                "reconstructed_NLL": best["metrics"]["reconstructed"]["NLL"],
                "reading": round10(best, arm),
                "interventions": intervention_rows(best, arm),
            },
            "last": {
                "pathology_only_C_index": last["metrics"]["pathology_only"]["C_index"],
                "observed_C_index": last["metrics"]["observed"]["C_index"],
                "reconstructed_C_index": last["metrics"]["reconstructed"]["C_index"],
                "pathology_only_NLL": last["metrics"]["pathology_only"]["NLL"],
                "observed_NLL": last["metrics"]["observed"]["NLL"],
                "reconstructed_NLL": last["metrics"]["reconstructed"]["NLL"],
                "reading": round10(last, arm),
                "interventions": intervention_rows(last, arm),
            },
            "ceiling_over_30_epochs": {
                "note": "maximum over the 30 development epochs; an optimistic upper "
                        "bound selected on the same validation split, not a reportable score",
                "observed_C_index": peak_observed["validation"]["observed"]["C_index"],
                "observed_epoch": peak_observed["epoch"],
                "pathology_only_C_index": peak_pathology["validation"]["pathology_only"]["C_index"],
                "pathology_only_epoch": peak_pathology["epoch"],
            },
            "config": entry["config"],
            "routing_prior_config": entry.get("routing_prior_config"),
            "full_patch_preflight": entry.get("full_patch_preflight"),
            "epoch_logs": entry["epoch_logs"],
        })
    return rows


def main_table(rows):
    lines = [
        "# BLCA DSS fold 0, seed 3, UNI 1024-d: 16-arm slot routing results",
        "",
        "Scope: BLCA DSS, fold 0, seed 3, UNI 1024-dimensional features, one shared",
        "patient split and one shared feature cache for all sixteen arms. Training draws",
        "at most 4096 patches per patient per epoch without replacement; validation uses",
        "every valid patch. Three reconstruction objectives are kept in every arm and",
        "every arm runs the full 30 epochs. `best.pt` is selected by the lowest",
        "development validation `observed NLL + 0.5 * reconstructed NLL`, ties broken",
        "towards the earlier epoch.",
        "",
        "## Main table",
        "",
        "BC is the Bhattacharyya coefficient between two slots' reading distributions at",
        "reading round 10, computed per patient over valid patches only and averaged over",
        "the valid slot pairs of that patient. A pair is saturated at BC >= 0.99. For the",
        "B arms the pairs are the seven local slots; the global slot is excluded.",
        "",
        "| Arm | Method | Best epoch | Pathology-only C-index | Full-modality C-index |"
        " Round-10 BC >= 0.99 | Round-10 mean BC | Slot-vector mean cosine |",
        "|---|---|---:|---:|---:|---:|---:|---:|",
    ]
    for row in rows:
        reading = row["best"]["reading"]
        lines.append(
            "| {arm} | {label} | {epoch} | {path} | {obs} | {sat} | {bc} | {cos} |".format(
                arm=row["arm"],
                label=row["label"],
                epoch=row["best_epoch"],
                path=number(row["best"]["pathology_only_C_index"]),
                obs=number(row["best"]["observed_C_index"]),
                sat=number(reading["saturated_pair_fraction"]),
                bc=number(reading["mean_pair_BC"]),
                cos=number(reading["slot_pair_cosine"]),
            )
        )
    lines += [
        "",
        "## Epoch-30 checkpoints",
        "",
        "| Arm | Epoch | Pathology-only C-index | Full-modality C-index | Round-10 BC >= 0.99 |"
        " Round-10 mean BC | Slot-vector mean cosine |",
        "|---|---:|---:|---:|---:|---:|---:|",
    ]
    for row in rows:
        reading = row["last"]["reading"]
        lines.append(
            "| {arm} | {epoch} | {path} | {obs} | {sat} | {bc} | {cos} |".format(
                arm=row["arm"],
                epoch=row["last_epoch"],
                path=number(row["last"]["pathology_only_C_index"]),
                obs=number(row["last"]["observed_C_index"]),
                sat=number(reading["saturated_pair_fraction"]),
                bc=number(reading["mean_pair_BC"]),
                cos=number(reading["slot_pair_cosine"]),
            )
        )
    lines += [
        "",
        "## Slot replacement replay",
        "",
        "Each checkpoint is replayed a second time with the slot vectors replaced before",
        "they are consumed by the readout: the A arms replace all eight slots with the",
        "patient's own slot mean, the B arms replace the seven local slots with the",
        "patient's global slot, and B11 additionally zeroes its explicit residual. The",
        "deltas below are the replayed value minus the original value, at the same",
        "checkpoint, on the same validation split.",
        "",
        "| Arm | Checkpoint | Replacement | Pathology-only C-index delta | Full-modality C-index delta |"
        " Full-modality mean abs logit delta |",
        "|---|---|---|---:|---:|---:|",
    ]
    for row in rows:
        for basis in ("best", "last"):
            for name, block in row[basis]["interventions"].items():
                lines.append(
                    "| {arm} | {basis} | {name} | {path} | {obs} | {logit} |".format(
                        arm=row["arm"],
                        basis=basis,
                        name=name,
                        path=number(block["metric_delta"]["pathology_only"]["C_index"]),
                        obs=number(block["metric_delta"]["observed"]["C_index"]),
                        logit=number(block["logit_delta"]["observed"]["mean_abs"], 6),
                    )
                )
    lines += [
        "",
        "## Maximum over the 30 development epochs",
        "",
        "The largest full-modality and pathology-only C-index reached at any of the 30",
        "epochs. These are maxima taken on the same validation split that selects the",
        "reported checkpoint, so they are optimistic upper bounds and are not reportable",
        "scores. They are listed because the gap between them and the selected checkpoint",
        "is large: the selection score picks epoch 1, 2 or 3 for every arm while the",
        "C-index peak usually arrives at epoch 4.",
        "",
        "| Arm | Peak full-modality C-index | Peak epoch | Peak pathology-only C-index | Peak epoch |",
        "|---|---:|---:|---:|---:|",
    ]
    for row in rows:
        ceiling = row["ceiling_over_30_epochs"]
        lines.append(
            "| {arm} | {obs} | {obs_ep} | {path} | {path_ep} |".format(
                arm=row["arm"],
                obs=number(ceiling["observed_C_index"]),
                obs_ep=ceiling["observed_epoch"],
                path=number(ceiling["pathology_only_C_index"]),
                path_ep=ceiling["pathology_only_epoch"],
            )
        )
    return "\n".join(lines) + "\n"


def main():
    data = json.loads(SUMMARY.read_text(encoding="utf-8"))
    rows = arm_rows(data)

    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "receipts").mkdir(exist_ok=True)
    (OUT / "tables").mkdir(exist_ok=True)

    report = {
        "schema": "sro_surv_blca_slot_routing_v1",
        "recorded_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "scope": data["scope"],
        "prepared_manifest_SHA256": data["prepared_manifest_SHA256"],
        "split_identity_sha256": data["split_identity_sha256"],
        "training_event_quantile_edges": data["training_event_quantile_edges"],
        "train_count": data["train_count"],
        "validation_count": data["validation_count"],
        "initial_shared_parameter_SHA256": data["initial_shared_parameter_SHA256"],
        "arms": rows,
    }
    (OUT / "slot_routing_summary.json").write_text(
        json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    (OUT / "tables" / "main_table.md").write_text(main_table(rows), encoding="utf-8")

    for entry in data["arms"]:
        source = SUITE / entry["arm"] / "receipt.json"
        if source.is_file():
            shutil.copyfile(source, OUT / "receipts" / f"{entry['arm']}_receipt.json")

    manifest = {}
    for path in sorted(OUT.rglob("*")):
        if path.is_file() and path.name != "manifest.json":
            manifest[path.relative_to(OUT).as_posix()] = {
                "bytes": path.stat().st_size,
                "sha256": sha256(path),
            }
    (OUT / "manifest.json").write_text(
        json.dumps(manifest, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    print(json.dumps({"published": str(OUT), "files": len(manifest), "arms": len(rows)}, indent=2))


if __name__ == "__main__":
    main()

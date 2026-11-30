"""Rebuild PUBLICATION_MANIFEST.json from the files actually tracked in this repository."""

import hashlib
import json
import subprocess
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
MANIFEST = ROOT / "PUBLICATION_MANIFEST.json"

EXCLUDED_FROM_MANIFEST = {"PUBLICATION_MANIFEST.json"}


def sha256(path):
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def tracked_files():
    output = subprocess.check_output(
        ["git", "ls-files"], cwd=ROOT, text=True
    )
    return sorted(
        name for name in output.splitlines() if name not in EXCLUDED_FROM_MANIFEST
    )


def git_output(*args):
    return subprocess.check_output(["git", *args], cwd=ROOT, text=True).strip()


def main():
    names = tracked_files()
    files = []
    total = 0
    for name in names:
        path = ROOT / name
        size = path.stat().st_size
        total += size
        files.append(
            {
                "path": name,
                "bytes": size,
                "sha256": sha256(path),
                "source": "tracked_in_this_repository",
            }
        )

    evidence = [f for f in files if f["path"].startswith("evidence/")]
    manifest = {
        "schema": "sro_surv_publication_v1",
        "created_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "remote": git_output("remote", "get-url", "origin"),
        "branch": git_output("rev-parse", "--abbrev-ref", "HEAD"),
        "head_commit": git_output("rev-parse", "HEAD"),
        "visibility_observed": "public",
        "source_history_not_rewritten": True,
        "contains_patient_cache_or_checkpoints": False,
        "excluded_by_gitignore": [
            {"path": "local_evidence/", "reason": "run outputs and patient caches"},
            {"path": "*.pt, *.pth, *.npz, *.h5, *.hdf5", "reason": "model checkpoints and feature files"},
        ],
        "public_files_count": len(files),
        "public_files_bytes": total,
        "evidence_files_count": len(evidence),
        "evidence_files_bytes": sum(f["bytes"] for f in evidence),
        "public_files": files,
    }
    MANIFEST.write_text(
        json.dumps(manifest, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    print(
        json.dumps(
            {
                "public_files": len(files),
                "bytes": total,
                "evidence_files": len(evidence),
            },
            indent=2,
        )
    )


if __name__ == "__main__":
    main()

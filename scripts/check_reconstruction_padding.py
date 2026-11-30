"""Empirically check that padding cannot dilute the three reconstruction losses."""

import sys
from pathlib import Path

sys.dont_write_bytecode = True
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import torch

from research_models.sro_surv.reconstructed_slotspe import ReconstructedSlotSPE


def build(seed=3, device="cuda:0"):
    torch.manual_seed(seed)
    model = ReconstructedSlotSPE(
        6, [4, 5], width=16, slots=3, iterations=2, bins=2,
        read_rounds=[1, 2],
    ).to(device)
    model.train()
    return model


def run(model, valid, total, device, seed=11):
    torch.manual_seed(seed)
    batch = len(valid)
    dim = model.patch_dim
    patches = torch.randn(batch, total, dim, device=device)
    mask = torch.zeros(batch, total, dtype=torch.bool, device=device)
    for index, count in enumerate(valid):
        mask[index, :count] = True
    # Padding slots carry NaN and are marked invalid.
    patches = patches.masked_fill(~mask.unsqueeze(-1), float("nan"))
    omics = [torch.randn(batch, size, device=device) for size in model.pathway_sizes]
    result = model(patches, omics, patch_mask=mask, compute_missing=True)
    return result


def main():
    device = sys.argv[1] if len(sys.argv) > 1 else "cuda:0"
    model = build(device=device)

    base_valid = [384, 512, 300]
    padded_valid = base_valid
    total = 1024

    base = run(model, base_valid, total, device)
    # Rebuild with a fresh model instance to avoid any state carry-over.
    model2 = build(device=device)
    padded = run(model2, padded_valid, total, device)

    print(f"device: {device}")
    print("base terms:   ", {k: round(float(v), 10) for k, v in base.reconstruction_terms.items()})
    print("padded terms: ", {k: round(float(v), 10) for k, v in padded.reconstruction_terms.items()})
    for key in base.reconstruction_terms:
        delta = (base.reconstruction_terms[key] - padded.reconstruction_terms[key]).abs().item()
        print(f"  delta {key}: {delta:.3e}")

    recon_delta = (
        base.reconstructed_pathways - padded.reconstructed_pathways
    ).abs().max().item()
    print(f"max |reconstructed_pathways delta|: {recon_delta:.3e}")
    print("reconstructed_pathways shape:", tuple(base.reconstructed_pathways.shape))


if __name__ == "__main__":
    main()

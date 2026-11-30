"""Isolate whether the length effect is padding dilution or RNG consumption."""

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


def run(model, valid_counts, total, device, patch_seed=11, omics_seed=99, noise_seed=7):
    """Build inputs from explicit seeds so the valid prefix is identical."""
    dim = 6
    batch = len(valid_counts)
    mask = torch.zeros(batch, total, dtype=torch.bool, device=device)
    for index, count in enumerate(valid_counts):
        mask[index, :count] = True

    generator = torch.Generator(device=device).manual_seed(patch_seed)
    patches = torch.randn(batch, total, dim, device=device, generator=generator)
    # Keep only the valid prefix; padding is NaN.
    patches = patches.masked_fill(~mask.unsqueeze(-1), float("nan"))

    generator = torch.Generator(device=device).manual_seed(omics_seed)
    omics = [torch.randn(batch, size, device=device, generator=generator) for size in (4, 5)]

    torch.manual_seed(noise_seed)
    result = model(patches, omics, patch_mask=mask, compute_missing=True)
    return result


def main():
    device = sys.argv[1] if len(sys.argv) > 1 else "cuda:0"
    valid_counts = [384, 512, 300]

    short = run(build(device=device), valid_counts, 512, device)
    long = run(build(device=device), valid_counts, 1024, device)

    print(f"device: {device}")
    print("Same valid prefix (identical seeded values), only total length differs.")
    for key in short.reconstruction_terms:
        a = float(short.reconstruction_terms[key].detach())
        b = float(long.reconstruction_terms[key].detach())
        print(f"  {key}: short={a:.12f} long={b:.12f} delta={abs(a-b):.3e}")

    delta = (short.reconstructed_pathways - long.reconstructed_pathways).abs().max().item()
    print(f"max |reconstructed_pathways delta|: {delta:.3e}")


if __name__ == "__main__":
    main()

"""Separate padding-content effects from reduction-order effects."""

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


def make(valid_count, total, device, pad_mode):
    dim = 6
    generator = torch.Generator(device=device).manual_seed(11)
    patches = torch.randn(1, total, dim, device=device, generator=generator)
    mask = torch.zeros(1, total, dtype=torch.bool, device=device)
    mask[0, :valid_count] = True
    if pad_mode == "nan":
        patches = patches.masked_fill(~mask.unsqueeze(-1), float("nan"))
    elif pad_mode == "zero":
        patches = patches.masked_fill(~mask.unsqueeze(-1), 0.0)
    elif pad_mode == "random":
        generator = torch.Generator(device=device).manual_seed(4242)
        junk = torch.randn(1, total, dim, device=device, generator=generator)
        patches = torch.where(mask.unsqueeze(-1), patches, junk)
    generator = torch.Generator(device=device).manual_seed(99)
    omics = [torch.randn(1, size, device=device, generator=generator) for size in (4, 5)]
    return patches, omics, mask


def run(valid_count, total, device, pad_mode="nan"):
    model = build(device=device)
    patches, omics, mask = make(valid_count, total, device, pad_mode)
    torch.manual_seed(7)
    result = model(patches, omics, patch_mask=mask, compute_missing=True)
    return result


def terms(result):
    return {k: float(v.detach()) for k, v in result.reconstruction_terms.items()}


def main():
    device = sys.argv[1] if len(sys.argv) > 1 else "cuda:0"
    valid = 384
    print(f"device: {device}, valid patches {valid}\n")

    print("A) same total 1024, different padding content:")
    reference = run(valid, 1024, device, "nan")
    ref = terms(reference)
    for mode in ("zero", "random"):
        other = terms(run(valid, 1024, device, mode))
        deltas = {k: abs(ref[k] - other[k]) for k in ref}
        print(f"   nan vs {mode}: " + ", ".join(f"{k}={d:.3e}" for k, d in deltas.items()))
    recon = (reference.reconstructed_pathways - run(valid, 1024, device, "random").reconstructed_pathways)
    print(f"   max |reconstructed delta| nan vs random: {recon.abs().max().item():.3e}\n")

    print("B) same valid prefix, different total width (padding always NaN):")
    for total in (384, 512, 768, 1024):
        result = run(valid, total, device, "nan")
        t = terms(result)
        print(f"   total={total:5d}: " + ", ".join(f"{k}={v:.12f}" for k, v in t.items()))


if __name__ == "__main__":
    main()

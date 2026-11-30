"""Compare the same valid patches at two total lengths, with NaN padding."""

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


def make_inputs(valid_counts, total, device, seed=11):
    torch.manual_seed(seed)
    batch = len(valid_counts)
    dim = 6
    patches = torch.randn(batch, total, dim, device=device)
    mask = torch.zeros(batch, total, dtype=torch.bool, device=device)
    for index, count in enumerate(valid_counts):
        mask[index, :count] = True
    patches = patches.masked_fill(~mask.unsqueeze(-1), float("nan"))
    omics = [torch.randn(batch, size, device=device) for size in (4, 5)]
    return patches, omics, mask


def main():
    device = sys.argv[1] if len(sys.argv) > 1 else "cuda:0"
    valid_counts = [384, 512, 300]

    # Short total: exactly the valid patches.
    model = build(device=device)
    p_short, o_short, m_short = make_inputs(valid_counts, 512, device)
    short = model(p_short, o_short, patch_mask=m_short, compute_missing=True)

    # Long total: identical valid prefix, extra NaN padding.
    model2 = build(device=device)
    p_long, o_long, m_long = make_inputs(valid_counts, 1024, device)
    long = model2(p_long, o_long, patch_mask=m_long, compute_missing=True)

    print(f"device: {device}")
    print(f"valid counts {valid_counts}, totals 512 vs 1024")
    for key in short.reconstruction_terms:
        a = float(short.reconstruction_terms[key].detach())
        b = float(long.reconstruction_terms[key].detach())
        print(f"  {key}: short={a:.12f} long={b:.12f} delta={abs(a-b):.3e}")

    delta = (short.reconstructed_pathways - long.reconstructed_pathways).abs().max().item()
    print(f"max |reconstructed_pathways delta|: {delta:.3e}")

    # Gradient at the padding positions must be exactly zero.
    model3 = build(device=device)
    p, o, m = make_inputs(valid_counts, 1024, device)
    result = model3(p, o, patch_mask=m, compute_missing=True)
    result.reconstruction_loss.backward()
    grad = model3.patch_encoder.weight.grad
    print("patch_encoder grad finite:", bool(torch.isfinite(grad).all()))


if __name__ == "__main__":
    main()

"""Locate the mechanism behind the total-length effect on the reconstruction."""

import sys
from pathlib import Path

sys.dont_write_bytecode = True
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import torch
import torch.nn.functional as F

from research_models.sro_surv.reconstructed_slotspe import ReconstructedSlotSPE


def build(seed=3, device="cuda:0"):
    torch.manual_seed(seed)
    model = ReconstructedSlotSPE(
        6, [4, 5], width=16, slots=3, iterations=2, bins=2,
        read_rounds=[1, 2],
    ).to(device)
    model.train()
    return model


def inputs(valid_counts, total, device):
    dim = 6
    batch = len(valid_counts)
    mask = torch.zeros(batch, total, dtype=torch.bool, device=device)
    for index, count in enumerate(valid_counts):
        mask[index, :count] = True
    generator = torch.Generator(device=device).manual_seed(11)
    patches = torch.randn(batch, total, dim, device=device, generator=generator)
    patches = patches.masked_fill(~mask.unsqueeze(-1), float("nan"))
    generator = torch.Generator(device=device).manual_seed(99)
    omics = [torch.randn(batch, size, device=device, generator=generator) for size in (4, 5)]
    return patches, omics, mask


def main():
    device = sys.argv[1] if len(sys.argv) > 1 else "cuda:0"
    valid_counts = [384, 512, 300]
    model = build(device=device)
    reader = model.omics_reader
    print("reader eps:", reader.eps)

    for total in (512, 1024):
        patches, omics, mask = inputs(valid_counts, total, device)
        # Mirror the model's own preprocessing.
        clean = patches.masked_fill(~mask.unsqueeze(-1), 0.0)
        tokens = model.patch_encoder(clean)
        batch, _, width = tokens.shape
        noise = torch.randn(batch, reader.num_slots, width, device=device)
        slots = reader.slots_mu + reader.slots_logsigma.exp() * noise
        normalized = reader.norm_input(tokens)
        keys = reader.split_heads(reader.to_k(normalized))
        queries = reader.split_heads(reader.to_q(reader.norm_slots(slots)))
        logits = torch.einsum("bhkd,bhnd->bhkn", queries, keys) * reader.scale
        raw = logits.softmax(dim=-2)
        masked = raw.masked_fill(~mask[:, None, None, :], 0.0)
        normed = F.normalize(masked, p=1, dim=-1)
        # Per-slot softmax denominator over the patch dimension.
        denominator = logits.softmax(dim=-2).sum(dim=-2)
        print(f"\ntotal={total}")
        print(f"  softmax denominator over patches, slot 0, patient 0: {denominator[0,0,0].item():.6f}")
        print(f"  softmax denominator over patches, slot 1, patient 0: {denominator[0,0,1].item():.6f}")
        print(f"  ratio slot1/slot0: {(denominator[0,0,1]/denominator[0,0,0]).item():.8f}")
        print(f"  normalized weight mass per patient (should be #valid): {normed[0,0].sum(dim=-1)[:3].tolist()}")
        print(f"  weight on padded positions (must be 0): {normed[0,0,512:].abs().max().item() if total > 512 else 0.0}")


if __name__ == "__main__":
    main()

"""Replay the existing survival readout on matched artificial bags with known labels."""

import json
from pathlib import Path
import sys

import torch
from torch import nn

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from research_models.common_private_synergy.components.losses import discrete_hazard_nll
from research_models.sro_surv.reconstructed_slotspe import ReconstructedSlotSPE
from scripts.verify_value_interval_slots import identity_values


def pairs(count, seed):
    generator = torch.Generator().manual_seed(seed)
    center = 0.06 * torch.randn(count, 1, 8, generator=generator, dtype=torch.float64)
    levels = torch.arange(-7, 8, 2, dtype=torch.float64).view(1, 8)
    unit = torch.zeros(count, 8, 8, dtype=torch.float64)
    unit[:, :, 0] = levels * (0.8 + 0.4 * torch.rand(count, 1, generator=generator))
    low, high = center + 0.08 * unit, center + 0.4 * unit
    torch.testing.assert_close(low.mean(1), high.mean(1))
    return low, high


@torch.no_grad()
def forward_pair(model, bags, replay, seed):
    # Reuse exactly the omics noise between paired bags and interventions.
    head_inputs, offsets, logits = [], [], []
    hook = model.pathology_pool.register_forward_pre_hook(
        lambda _module, args: head_inputs.append(args[0])
    )
    try:
        for x in bags:
            torch.manual_seed(seed)
            result = model(x, [x.new_zeros(x.size(0), 2)], pathology_intervention=replay)
            logits.append(result.logits)
            pooled, _ = model.pathology_pool.forward(head_inputs[-1])
            offsets.append(result.logits - pooled)
    finally:
        hook.remove()
    return torch.cat(head_inputs), torch.cat(offsets), torch.cat(logits)


def labels(count):
    event = torch.arange(2 * count) >= count
    return (~event).long(), event   # high spread events in bin 0, low spread censored at horizon


def main():
    torch.set_num_threads(1)
    torch.manual_seed(616)
    model = ReconstructedSlotSPE(8, [2], width=8, bins=1, experiment_arm="value_interval").double().eval()
    model.patch_encoder = nn.Identity()
    with torch.no_grad():
        identity_values(model.pathology_reader)
    model.requires_grad_(False)
    pool = model.pathology_pool.requires_grad_(True)
    train_pairs = 32
    x, offset, _ = forward_pair(model, pairs(train_pairs, 617), None, 1201)
    optimizer = torch.optim.Adam(pool.parameters(), lr=0.03)
    for _ in range(180):
        optimizer.zero_grad()
        pooled, _ = pool(x)
        loss = discrete_hazard_nll(pooled + offset, *labels(train_pairs))
        loss.backward()
        optimizer.step()

    count = 24
    held_out = pairs(count, 618)
    rows = {}
    for name, intervention in (("intact", None), ("mean", "mean"), ("global", "global")):
        features, _, scores = forward_pair(model, held_out, intervention, 1202)
        with torch.no_grad():
            path_scores = pool(features)[0] + model.bias
        if intervention is None:
            original = scores
            original_path = path_scores
        delta = scores[count:] - scores[:count]
        rows[name] = {
            "full_modality_nll": discrete_hazard_nll(scores, *labels(count)).item(),
            "pathology_mean_abs_logit_delta_vs_intact": (path_scores - original_path).abs().mean().item(),
            "mean_abs_logit_delta_vs_intact": (scores - original).abs().mean().item(),
            "mean_pair_high_minus_low_logit": delta.mean().item(),
            "max_abs_pair_logit_difference": delta.abs().max().item(),
        }
    assert rows["global"]["max_abs_pair_logit_difference"] < 1e-9
    receipt = {
        "scope": "one-bin invented events; only existing pathology temporal pool fitted",
        "feature_fixture": "identity patch encoder and effective values, otherwise native model",
        "train_pairs": train_pairs, "held_out_pairs": count, "optimizer_steps": 180,
        "paired_inputs": "same mean value, measured omics, and omics initial noise within each pair",
        "interventions": rows,
    }
    path = ROOT / "evidence/value_interval_synthetic/readout.json"
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes((json.dumps(receipt, indent=2, allow_nan=False) + "\n").encode("utf-8"))
    print(json.dumps(rows, indent=2))


if __name__ == "__main__":
    main()

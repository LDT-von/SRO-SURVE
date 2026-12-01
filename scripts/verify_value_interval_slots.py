"""CPU-only, ten-round mechanism checks on invented bags. No patient files required."""

import argparse
import copy
import json
import math
from pathlib import Path
import sys
from unittest.mock import patch

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from research_models.sro_surv.reconstructed_slotspe import _SlotReader
from research_models.sro_surv.value_interval_reader import ValueIntervalReader
from slotspe_proof.slot_diversity_losses import slot_read_overlap_loss


WIDTH, SLOTS, ROUNDS, GAP = 8, 8, 10, 0.05
TOL = 1e-10


def reader():
    return ValueIntervalReader(SLOTS, WIDTH, heads=8, iters=ROUNDS, gap=GAP, scale=1.0).double().eval()


def identity_values(model):
    # Combined multi-head values are exactly the input tokens in this fixture.
    model.norm_input = nn.Identity()
    for layer in [model.to_v, model.combine_heads]:
        layer.weight.zero_()
        layer.bias.zero_()
        layer.weight[:WIDTH, :WIDTH].copy_(torch.eye(WIDTH))
    return model


def bag(centers):
    center = torch.tensor(centers, dtype=torch.float64)
    sign = torch.tensor([-1., 1.], dtype=torch.float64).repeat(len(centers))
    x = torch.zeros(1, sign.numel(), WIDTH, dtype=torch.float64)
    x[0, :, 0] = center.repeat_interleave(2) + 0.02 * sign
    x[0, :, 1] = 0.4 * sign
    x[0, :, 2] = 0.3
    return x


def capture(model, x, mask=None, **options):
    history = {name: [] for name in ("A", "U", "H", "S", "groups", "axis")}

    def record(step, *values):
        assert step == len(history["A"]) + 1 and len(values) == len(history)
        for name, value in zip(history, values):
            history[name].append(value.detach().clone())

    output = model(x, mask, on_step=record, **options)
    traces = {name: torch.stack(values) for name, values in history.items()}
    assert len(traces["S"]) == ROUNDS
    torch.testing.assert_close(traces["S"][-1], output)
    return traces


def max_error(a, b):
    return (a - b).abs().max().item()


def pair_stats(a, u, s, groups):
    group, inverse = groups.unique(sorted=True, return_inverse=True)
    count = len(group)
    # With eight fixed interface rows, some rows are exact copies. Count each
    # distinct evidence group once; single-group pair statistics are undefined.
    representatives = torch.stack([(inverse == i).nonzero()[0, 0] for i in range(count)])
    a, u, s = [t[representatives] for t in (a, u, s)]
    result = {"groups": count, "bc_mean": None, "u_l2_min": None, "s_l2_min": None,
              "s_cos_mean": None, "s_cos_max": None}
    if count < 2:
        return result
    i, j = torch.triu_indices(count, count, offset=1)
    cosine = F.cosine_similarity(s[i], s[j])
    result.update(bc_mean=float((a[i].sqrt() * a[j].sqrt()).sum(-1).mean()),
                  u_l2_min=float((u[i] - u[j]).norm(dim=-1).min()),
                  s_l2_min=float((s[i] - s[j]).norm(dim=-1).min()),
                  s_cos_mean=float(cosine.mean()), s_cos_max=float(cosine.max()))
    return result


def round_metrics(t):
    return [{"step": i + 1, **pair_stats(t["A"][i, 0], t["U"][i, 0],
                                         t["S"][i, 0], t["groups"][i, 0])}
            for i in range(ROUNDS)]


def compare_traces(t, v, names=("A", "U", "S")):
    return {name: max_error(t[name], v[name]) for name in names}


def check_protected_geometry(trace, projected_values, dim, scale=1.0):
    content = projected_values[:, :, dim]
    center = content.mean(-1, keepdim=True)
    radius = (content - center).abs().amax(-1, keepdim=True)
    z = 0.8 * (trace["U"][..., dim] - center) / (scale + radius)
    state = trace["S"]
    torch.testing.assert_close(state[..., dim] / math.sqrt(WIDTH), z)
    torch.testing.assert_close(state.norm(dim=-1), torch.full_like(z, math.sqrt(WIDTH)))
    i, j = torch.triu_indices(SLOTS, SLOTS, offset=1)
    cosine = F.cosine_similarity(state[:, :, i, :], state[:, :, j, :], dim=-1)
    lower = (z[..., i] - z[..., j]).square() / 2
    slack = 1 - cosine - lower
    assert torch.all(slack >= -TOL)
    return {"pairs_checked": slack.numel(), "min_lower_bound_for_one_minus_cos": lower.min().item(),
            "min_observed_slack": slack.min().item()}


def sro_gradient():
    rows = []
    gen = torch.Generator().manual_seed(2301)
    initial = torch.randn(1, 8, 1, 17, dtype=torch.float64, generator=gen).expand(-1, -1, 8, -1)
    direction = torch.randn(initial.shape, dtype=torch.float64, generator=gen)
    valid = torch.ones(1, 17, dtype=torch.bool)
    valid[0, -1] = False
    for amplitude in (0.0, 0.1):
        logits = (initial + amplitude * direction).requires_grad_()
        weights = (logits.softmax(-2) + 1e-8).masked_fill(~valid[:, None, None, :], 0.)
        loss, _ = slot_read_overlap_loss(F.normalize(weights, p=1, dim=-1), valid, 0.9)
        grad, = torch.autograd.grad(loss, logits)
        rows.append({"perturbation": amplitude, "loss": loss.item(),
                     "max_abs_logit_grad": grad.abs().max().item(),
                     "max_abs_padding_grad": grad[..., -1].abs().max().item()})
    assert abs(rows[0]["loss"] - 1.0) < TOL and rows[0]["max_abs_logit_grad"] < TOL
    assert rows[1]["max_abs_logit_grad"] > 1e-8 and rows[1]["max_abs_padding_grad"] == 0
    return rows


class ConstantCandidate(nn.Module):
    def forward(self, values, prev):
        return torch.ones_like(prev) * 3.


@torch.no_grad()
def validate(out):
    torch.manual_seed(2311)
    centers = [-1.75, -1.25, -0.75, -0.25, 0.25, 0.75, 1.25, 1.75]
    x = bag(centers)
    changed = bag([-1.75, -1.4, -0.6, -0.1, 0.1, 0.6, 1.4, 1.75])
    flat = x.mean(1, keepdim=True).expand_as(x).clone()
    torch.testing.assert_close(x.mean(1), changed.mean(1), atol=TOL, rtol=0)
    model = identity_values(reader())
    signal = capture(model, x)
    identical = capture(model, flat)
    assert not signal["axis"].any() and signal["groups"].max().item() == 7
    assert identical["groups"].unique().numel() == 1
    for name in ("A", "U", "S"):
        assert max_error(identical[name], identical[name][:, :, :1]) < TOL
    torch.testing.assert_close(signal["U"], signal["A"] @ x)
    angular_bound = check_protected_geometry(signal, x, 0)
    profile = round_metrics(signal)
    assert all(p["bc_mean"] == 0 and p["u_l2_min"] > GAP and p["s_l2_min"] > GAP for p in profile)
    global_state = capture(model, x, global_read=True)
    assert (global_state["A"] - 1 / x.shape[1]).abs().max() < TOL
    assert max_error(global_state["S"], global_state["S"][:, :, :1]) < TOL

    paired = capture(model, changed)
    counterfactual = compare_traces(signal, paired)
    assert all(max_error(signal[n][i], paired[n][i]) > 1e-3 for n in ("U", "S") for i in range(ROUNDS))
    changed_global = capture(model, changed, global_read=True)
    global_pair_error = compare_traces(global_state, changed_global)
    assert max(global_pair_error.values()) < TOL
    # Exchange two feature channels with zero bag means. The patient-defined
    # coordinate must move with the input even at the very same slot number.
    moved = x[:, :, [1, 0, 2, 3, 4, 5, 6, 7]]
    moved_trace = capture(model, moved)
    assert (moved_trace["axis"] == 1).all()
    check_protected_geometry(moved_trace, moved, 1)
    moved_global = capture(model, moved, global_read=True)
    global_axis_test = compare_traces(global_state, moved_global)
    assert max(global_axis_test.values()) < TOL

    zero_values = copy.deepcopy(model)
    zero_values.to_v.weight.zero_()
    zero_values.to_v.bias.zero_()
    zero_values.combine_heads.bias.zero_()
    no_signal = capture(zero_values, x)
    assert no_signal["groups"].unique().numel() == 1 and not no_signal["U"].any()
    no_signal_error = {n: max_error(no_signal[n], no_signal[n][:, :, :1]) for n in ("A", "U", "S")}
    assert max(no_signal_error.values()) < TOL

    # Intervene only on values after keys and queries, so the common bias
    # isolates the high-cosine geometry of A @ V with disjoint supports.
    large_common = copy.deepcopy(model)
    large_common.combine_heads.bias[2] += 1000.
    common_trace = capture(large_common, x)
    final_u = common_trace["U"][-1, 0]
    i, j = torch.triu_indices(SLOTS, SLOTS, offset=1)
    common_stats = round_metrics(common_trace)[-1]
    common_stats["u_cos_mean"] = F.cosine_similarity(final_u[i], final_u[j]).mean().item()
    assert common_stats["u_cos_mean"] > 0.999 and common_stats["u_l2_min"] > GAP
    assert common_stats["s_l2_min"] > GAP and common_stats["bc_mean"] == 0
    perm = torch.randperm(x.size(1))
    permuted = capture(model, x[:, perm])
    permuted["A"] = permuted["A"][..., perm.argsort()]
    permutation = compare_traces(signal, permuted)
    assert max(permutation.values()) < TOL

    row_order = torch.tensor([5, 2, 7, 0, 6, 3, 1, 4])
    original_partition = model._partition

    def relabel_support(values, valid):
        support, groups, axis = original_partition(values, valid)
        return support[:, row_order], groups[:, row_order], axis

    with patch.object(model, "_partition", side_effect=relabel_support):
        relabeled = capture(model, x)
    inverse = row_order.argsort()
    row_errors = {name: max_error(signal[name], relabeled[name][:, :, inverse])
                  for name in ("A", "U", "H", "S", "groups")}
    assert max(row_errors.values()) < TOL

    few = bag([-1, 0, 1])
    copies = capture(model, few)
    copy_err = {}
    for name in ("A", "U", "S"):
        errors = []
        for group in copies["groups"][0, 0].unique():
            group_rows = copies[name][:, 0, copies["groups"][0, 0] == group]
            errors.append(max_error(group_rows, group_rows[:, :1]))
        copy_err[name] = max(errors)
    assert copies["groups"].unique().numel() == 3 and max(copy_err.values()) < TOL

    mixed = torch.cat((x, flat))
    padded = torch.cat((mixed, torch.full_like(mixed[:, :3], 10000.)), dim=1)
    mask = torch.arange(padded.size(1)).expand(2, -1) < x.size(1)
    padded_trace = capture(model, padded, mask)
    padding_error = {}
    for name in ("A", "U", "S"):
        actual = padded_trace[name]
        if name == "A":
            assert not actual[..., -3:].any()
            actual = actual[..., :-3]
        padding_error[name] = max_error(actual, torch.cat((signal[name], identical[name]), dim=1))
    assert max(padding_error.values()) < TOL
    one = capture(model, padded[:1, :1])
    assert one["groups"].unique().numel() == 1 and (one["A"] == 1).all()
    assert max_error(one["S"], one["S"][:, :, :1]) < TOL
    try:
        model(padded, torch.zeros_like(mask))
    except ValueError:
        pass
    else:
        raise AssertionError("an empty bag must be rejected")

    reinitialized = copy.deepcopy(model)
    reinitialized.slots_mu.copy_(torch.linspace(-1., 1., WIDTH))
    other = capture(reinitialized, x)
    other_stats = round_metrics(other)
    assert all(row["s_l2_min"] > GAP for row in other_stats)
    # Resetting the shared state between rounds would repeat A1 on a fixed bag.
    feedback = max_error(signal["A"][1], signal["A"][0])
    assert feedback > 1e-7

    ablated = copy.deepcopy(model)
    ablated.gru = ConstantCandidate()
    for p in ablated.mlp.parameters():
        p.zero_()
    ablated.to_q.weight.zero_()
    protected_trace = capture(ablated, x)
    mask_only = capture(ablated, x, protect=False)
    ablation = compare_traces(protected_trace, mask_only, ("A", "U", "H"))
    assert max(ablation.values()) == 0
    assert max_error(mask_only["S"], mask_only["S"][:, :, :1]) == 0
    assert min(m["s_l2_min"] for m in round_metrics(protected_trace)) > GAP

    native = _SlotReader(SLOTS, WIDTH, heads=8, iters=ROUNDS).double().eval()
    native_trace = []
    native_s = native(x, noise=torch.zeros(1, SLOTS, WIDTH, dtype=x.dtype),
                      on_read=lambda i, a: native_trace.append(a))
    assert all(max_error(a, a[:, :, :1, :]) < TOL for a in native_trace)
    assert max_error(native_s, native_s[:, :1]) < TOL
    realistic = capture(reader(), torch.randn(2, 30, WIDTH, dtype=x.dtype))
    assert torch.isfinite(realistic["S"]).all()

    out.mkdir(parents=True, exist_ok=True)
    arrays = {"different_input": x.numpy(), "identical_input": flat.numpy(),
              "different_common_S0": model.slots_mu.expand(1, SLOTS, -1).numpy().copy(),
              "identical_common_S0": model.slots_mu.expand(1, SLOTS, -1).numpy().copy()}
    for label, trace in [("different", signal), ("identical", identical)]:
        for name, values in trace.items():
            arrays[f"{label}_{name}"] = values.numpy()
    np.savez_compressed(out / "ten_rounds.npz", **arrays)
    return {
        "scope": "invented CPU float64 bags; no outcome labels, training, or patient inputs",
        "seed": 2311, "width": WIDTH, "slots": SLOTS, "rounds": ROUNDS, "gap": GAP, "scale": 1.,
        "archive_axes": "round, batch, slot, patch (A) or channel (U, H, S); groups/axis omit trailing dimensions",
        "different": profile, "identical": round_metrics(identical),
        "different_bag_angular_bound": angular_bound,
        "identical_position_max_difference": {n: max_error(identical[n], identical[n][:, :, :1])
                                             for n in ("A", "U", "S")},
        "same_global_mean_changed_content_max_abs_delta": counterfactual,
        "same_global_mean_global_read_max_abs_error": global_pair_error,
        "same_global_mean_different_axis_global_read_max_abs_error": global_axis_test,
        "channel_swap_changes_patient_axis": [int(signal["axis"][0, 0]), int(moved_trace["axis"][0, 0])],
        "heterogeneous_tokens_zero_value_projection": {"groups": 1, "max_difference": no_signal_error},
        "common_orthogonal_value_bias_1000_final": common_stats,
        "one_valid_patch_groups": 1, "all_padding_rejected": True,
        "permuted_patches_max_abs_error": permutation, "padded_batch_max_abs_error": padding_error,
        "relabel_slot_positions_then_invert_max_abs_error": row_errors,
        "three_groups_same_group_copy_max_abs_error": copy_err,
        "new_shared_initial_state_min_S_distance_over_all_rounds": min(p["s_l2_min"] for p in other_stats),
        "A_round2_minus_round1_max_abs": feedback,
        "constant_candidate_same_A_U_H_errors": ablation,
        "constant_candidate_final_protected": round_metrics(protected_trace)[-1],
        "constant_candidate_final_routing_only": round_metrics(mask_only)[-1],
        "uniform_global_final_S_position_max_difference": max_error(global_state["S"][-1], global_state["S"][-1, :, :1]),
        "A0_equal_initial_state_final_S_position_max_difference": max_error(native_s, native_s[:, :1]),
        "native_transform_smoke_active_groups_per_bag": [len(g.unique()) for g in realistic["groups"][-1]],
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=ROOT / "evidence" / "value_interval_synthetic")
    args = parser.parse_args()
    torch.set_num_threads(1)
    report = validate(args.output)
    report["sro_native_logits_gradient"] = sro_gradient()
    path = args.output / "verification.json"
    path.write_bytes((json.dumps(report, indent=2, allow_nan=False) + "\n").encode("utf-8"))
    print(path)

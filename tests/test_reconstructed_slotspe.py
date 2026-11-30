import json

import pytest
import torch

from research_models.common_private_synergy.components.losses import discrete_hazard_nll
from research_models.sro_surv import reconstructed_slotspe
from research_models.sro_surv.reconstructed_slotspe import ReconstructedSlotSPE
from third_party.SlotSPE.models.slot_attention import MultiHeadSlotAttention


@pytest.fixture(scope="module", autouse=True)
def use_one_torch_thread():
    threads = torch.get_num_threads()
    torch.set_num_threads(1)
    yield
    torch.set_num_threads(threads)


@pytest.fixture
def inputs():
    torch.manual_seed(73)
    sizes = [2, 3, 5]
    model = ReconstructedSlotSPE(6, sizes, width=16, slots=3, iterations=2)
    patches = torch.randn(2, 5, 6)
    pathways = [torch.randn(2, size) for size in sizes]
    patch_mask = torch.tensor([[True, True, True, False, False], [True] * 5])
    return model, patches, pathways, patch_mask


@pytest.mark.parametrize("second_censored", [False, True])
def test_validation_report_with_tied_times(inputs, tmp_path, second_censored):
    from scripts.check_scaled16_synthetic import invent_prepared
    from scripts.run_reconstructed_slotspe import NativeInputs, PREDICTIONS, PreparedStore, evaluate

    model, *_ = inputs
    sizes = [2, 3, 5]
    manifest = invent_prepared(tmp_path, count=2, sizes=sizes)
    ids = manifest["folds"]["0"]["val"]
    for pid, censored in zip(ids, [False, second_censored]):
        manifest["patients"][pid].update(time=1.0, censor=float(censored))

    report = evaluate(
        model, PreparedStore(tmp_path, manifest), ids, NativeInputs(sizes),
        torch.tensor([2., 3., 4.], dtype=torch.float64),
        {"seed": 3, "patches": 5, "batch_size": 2}, torch.device("cpu"),
    )
    json.dumps(report, allow_nan=False)
    for name in PREDICTIONS:
        c_index = report[name]["C_index"]
        if second_censored:
            assert 0.0 <= c_index <= 1.0
        else:
            assert c_index is None


def test_omics_missing_forward_depends_only_on_wsi_and_uses_gate(inputs, monkeypatch):
    model, patches, pathways, patch_mask = inputs
    model.eval()
    with torch.no_grad():
        torch.manual_seed(101)
        paired = model(patches, pathways, patch_mask, compute_missing=True)
        torch.manual_seed(101)
        observed = model(patches, pathways, patch_mask)
        torch.testing.assert_close(paired.logits, observed.logits)
        assert observed.missing_logits is None
        torch.manual_seed(101)
        perturbed = model(
            patches, [pathway.add(6) for pathway in pathways], patch_mask,
            compute_missing=True,
        )
        torch.testing.assert_close(paired.missing_logits, perturbed.missing_logits)
        assert not torch.allclose(paired.logits, perturbed.logits)

        def reject_omics_input(*_args):
            pytest.fail("raw RNA encoder was called with omics missing")

        monkeypatch.setattr(model, "_encode_omics", reject_omics_input)
        torch.manual_seed(101)
        missing = model(patches, patch_mask=patch_mask)

    assert missing.logits.shape == (2, 4)
    assert missing.reconstructed_pathways.shape == (2, 3, 16)
    assert missing.reconstruction_loss is None
    torch.testing.assert_close(missing.logits, missing.missing_logits)
    torch.testing.assert_close(missing.logits, paired.missing_logits)
    torch.testing.assert_close(missing.pathology_logits, paired.pathology_logits)
    torch.testing.assert_close(missing.reconstructed_pathways, paired.reconstructed_pathways)

    gate = model.missing_gate_logits.sigmoid()
    torch.testing.assert_close(gate, torch.full_like(gate, 0.25))
    correction = missing.unattenuated_missing_logits - missing.pathology_logits
    assert torch.linalg.vector_norm(correction) > 0
    torch.testing.assert_close(
        missing.logits, missing.pathology_logits + gate * correction,
    )


def test_paired_forward_pools_all_slots_and_backpropagates(inputs):
    model, patches, pathways, patch_mask = inputs
    patches.requires_grad_()
    for pathway in pathways:
        pathway.requires_grad_()

    output = model(patches, pathways, patch_mask, compute_missing=True, collect_sro=True)

    assert output.logits.shape == output.missing_logits.shape == (2, 4)
    assert output.reconstruction_loss.ndim == 0
    assert set(output.read_penalties) == {"pathology", "omics"}
    assert set(output.pool_weights) >= {"pathology", "omics", "reconstructed_omics"}
    for name in ("pathology", "omics", "reconstructed_omics"):
        weights = output.pool_weights[name]
        assert weights.shape == (2, 3, 4)
        assert (weights >= 0.2 / 3 - 1e-7).all()
        torch.testing.assert_close(weights.sum(dim=1), torch.ones(2, 4))
    for penalty in output.read_penalties.values():
        assert penalty.ndim == 0
        assert penalty.requires_grad
        assert torch.isfinite(penalty)

    terms = output.reconstruction_terms
    assert set(terms) == {"wsi_to_omics_MSE", "pathology_self_cosine_loss", "omics_self_MSE"}
    torch.testing.assert_close(output.reconstruction_loss, sum(terms.values()))
    for key, head, reader in (
        ("pathology_self_cosine_loss", model.pathology_reconstruction_head, model.pathology_reader),
        ("omics_self_MSE", model.omics_reconstruction_head, model.omics_reader),
        ("wsi_to_omics_MSE", model.reconstruction_head, model.omics_reader),
    ):
        gradients = torch.autograd.grad(
            terms[key], (head.cross_attn.in_proj_weight, reader.to_v.weight), retain_graph=True,
        )
        assert all(torch.isfinite(g).all() and torch.count_nonzero(g) for g in gradients)

    non_observed_objectives = output.missing_logits.sum() + terms["wsi_to_omics_MSE"]
    target_gradients = torch.autograd.grad(
        non_observed_objectives, pathways, allow_unused=True, retain_graph=True,
    )
    assert all(gradient is None for gradient in target_gradients)
    reconstruction_gradient, = torch.autograd.grad(
        non_observed_objectives, output.reconstructed_pathways, retain_graph=True,
    )
    assert torch.linalg.vector_norm(reconstruction_gradient) > 0

    intervals = torch.tensor([0, 3])
    event = torch.tensor([True, False])
    loss = (
        discrete_hazard_nll(output.logits, intervals, event)
        + discrete_hazard_nll(output.missing_logits, intervals, event)
        + discrete_hazard_nll(output.pathology_logits, intervals, event)
        + output.reconstruction_loss
        + sum(output.read_penalties.values())
    )
    loss.backward()
    assert torch.isfinite(loss)
    assert model.missing_gate_logits.grad is not None
    assert torch.linalg.vector_norm(model.missing_gate_logits.grad) > 0
    assert patches.grad is not None
    assert torch.linalg.vector_norm(patches.grad[patch_mask]) > 0
    assert torch.count_nonzero(patches.grad[~patch_mask]) == 0
    for pathway in pathways:
        assert pathway.grad is not None
        assert torch.linalg.vector_norm(pathway.grad) > 0


def test_invalid_padded_patches_do_not_change_predictions_or_sro(inputs):
    model, patches, pathways, patch_mask = inputs
    model.train()
    perturbed = patches.clone()
    perturbed[~patch_mask] = float("nan")
    with torch.no_grad():
        torch.manual_seed(181)
        original = model(patches, pathways, patch_mask, compute_missing=True, collect_sro=True)
        torch.manual_seed(181)
        modified = model(perturbed, pathways, patch_mask, compute_missing=True, collect_sro=True)

    torch.testing.assert_close(original.logits, modified.logits)
    torch.testing.assert_close(original.missing_logits, modified.missing_logits)
    torch.testing.assert_close(original.reconstructed_pathways, modified.reconstructed_pathways)
    torch.testing.assert_close(original.read_penalties, modified.read_penalties)
    torch.testing.assert_close(original.reconstruction_terms, modified.reconstruction_terms)


def test_sro_runs_all_ten_observed_rounds_and_honors_round_selection(inputs, monkeypatch):
    _, patches, pathways, patch_mask = inputs
    full = ReconstructedSlotSPE(6, [2, 3, 5], width=16, slots=3).eval()
    selected = ReconstructedSlotSPE(
        6, [2, 3, 5], width=16, slots=3, read_rounds=(2, 5, 10),
    ).eval()
    selected.load_state_dict(full.state_dict())
    original_overlap_loss = reconstructed_slotspe.slot_read_overlap_loss
    calls = []

    def record_overlap(weights, valid_mask, margin):
        loss, stats = original_overlap_loss(weights, valid_mask, margin)
        calls.append((weights.detach(), valid_mask, loss.detach()))
        return loss, stats

    monkeypatch.setattr(reconstructed_slotspe, "slot_read_overlap_loss", record_overlap)
    with torch.no_grad():
        torch.manual_seed(137)
        full_result = full(patches, pathways, patch_mask, compute_missing=True, collect_sro=True)
        all_rounds = calls.copy()
        calls.clear()
        torch.manual_seed(137)
        selected_result = selected(
            patches, pathways, patch_mask, compute_missing=True, collect_sro=True,
        )

    assert len(all_rounds) == 20
    assert len(calls) == 6
    for modal_offset, name in enumerate(("pathology", "omics")):
        full_calls = all_rounds[modal_offset * 10:(modal_offset + 1) * 10]
        selected_calls = calls[modal_offset * 3:(modal_offset + 1) * 3]
        expected_mask = patch_mask if name == "pathology" else torch.ones(2, 3, dtype=torch.bool)
        for (all_weights, valid_mask, _), (part_weights, _, _) in zip(
            (full_calls[1], full_calls[4], full_calls[9]), selected_calls,
        ):
            torch.testing.assert_close(valid_mask, expected_mask)
            torch.testing.assert_close(all_weights, part_weights)
        torch.testing.assert_close(
            full_result.read_penalties[name], torch.stack([call[2] for call in full_calls]).mean(),
        )
        torch.testing.assert_close(
            selected_result.read_penalties[name],
            torch.stack([call[2] for call in selected_calls]).mean(),
        )
    torch.testing.assert_close(full_result.logits, selected_result.logits)
    torch.testing.assert_close(full_result.missing_logits, selected_result.missing_logits)


def test_unpadded_slot_reader_preserves_native_forward_and_gradient(inputs):
    model = inputs[0]
    reader = model.pathology_reader
    native = MultiHeadSlotAttention(3, 16, heads=8, iters=2)
    native.load_state_dict(reader.state_dict())
    embedded = torch.randn(2, 5, 16, requires_grad=True)
    valid_mask = torch.ones(2, 5, dtype=torch.bool)

    torch.manual_seed(163)
    reference = native(embedded)
    torch.manual_seed(163)
    result = reader(embedded, valid_mask)
    torch.testing.assert_close(result, reference)
    reference_gradient, = torch.autograd.grad(reference.square().sum(), embedded)
    result_gradient, = torch.autograd.grad(result.square().sum(), embedded)
    torch.testing.assert_close(result_gradient, reference_gradient)

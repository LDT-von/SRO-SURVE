"""Synthetic regression checks for the matched pathology readers."""

import pytest
import torch

from research_models.sro_surv.pathology_routing import (
    PathologyRoutingReader,
    _genesis_masks,
    _geometry,
)


@pytest.mark.parametrize("arm", ["A3", *(f"B{i}" for i in range(12))])
def test_reader_masks_padding_and_backpropagates(arm):
    torch.manual_seed(3)
    reader = PathologyRoutingReader(8, 8, heads=2, iters=2, arm=arm).eval()
    tokens = torch.randn(2, 5, 8, requires_grad=True)
    valid = torch.tensor([[True] * 5, [True, False, False, False, False]])
    noise = torch.randn(2, 8, 8)
    prior = torch.rand(2, 7, 5) if arm in {"B8", "B9", "B10", "B11"} else None
    history = []
    out = reader(
        tokens, valid, noise=noise, raw_features=tokens, prior=prior,
        on_read=lambda step, weights: history.append((step, weights)),
    )
    assert out.shape == (2, 8, 8)
    assert torch.isfinite(out).all()
    assert [step for step, _ in history] == [1, 2]
    for _, weights in history:
        assert weights.shape == (2, 2, 8 if arm == "A3" else 7, 5)
        assert torch.isfinite(weights).all()
        assert not weights[1, :, :, 1:].count_nonzero()
        row_mass = weights.sum(dim=-1)
        torch.testing.assert_close(row_mass, (row_mass != 0).to(row_mass.dtype))
    out.square().sum().backward()
    assert tokens.grad is not None
    assert torch.isfinite(tokens.grad).all()
    assert tokens.grad[0].count_nonzero()
    assert not tokens.grad[1, 1:].count_nonzero()

    padded = torch.cat((tokens.detach(), torch.randn(2, 3, 8)), dim=1)
    padded_valid = torch.cat((valid, torch.zeros(2, 3, dtype=torch.bool)), dim=1)
    padded_prior = None if prior is None else torch.cat((prior, torch.rand(2, 7, 3)), dim=-1)
    with torch.no_grad():
        padded_out = reader(
            padded, padded_valid, noise=noise, raw_features=padded, prior=padded_prior
        )
    torch.testing.assert_close(out.detach(), padded_out, atol=2e-5, rtol=2e-5)


def test_permuted_genesis_preserves_patient_mask_masses_and_overlap():
    torch.manual_seed(3)
    features = torch.randn(1, 20, 16)
    valid = torch.ones(1, 20, dtype=torch.bool)
    unit = _geometry(features, valid)
    real = _genesis_masks(unit, valid, 7, seed=3, permute=False)
    permuted = _genesis_masks(unit, valid, 7, seed=3, permute=True)
    assert not torch.allclose(real, permuted)
    torch.testing.assert_close(real.sum(dim=1), torch.ones_like(valid, dtype=real.dtype))
    torch.testing.assert_close(real.sum(dim=-1), permuted.sum(dim=-1))
    torch.testing.assert_close(
        real.sqrt() @ real.sqrt().transpose(-1, -2),
        permuted.sqrt() @ permuted.sqrt().transpose(-1, -2),
    )


def test_all_readers_keep_native_recurrent_parameter_shapes():
    constructor = dict(num_slots=8, dim=8, heads=2, iters=2)
    torch.manual_seed(3)
    first = PathologyRoutingReader(**constructor, arm="A3").state_dict()
    torch.manual_seed(3)
    second = PathologyRoutingReader(**constructor, arm="B7").state_dict()
    assert first.keys() == second.keys()
    for key in first:
        torch.testing.assert_close(first[key], second[key])


def test_mesh_runs_sharpening_in_no_grad_evaluation():
    torch.manual_seed(3)
    constructor = dict(num_slots=8, dim=8, heads=2, iters=2)
    reference = PathologyRoutingReader(**constructor, arm="B6").eval()
    mesh = PathologyRoutingReader(**constructor, arm="B7").eval()
    mesh.load_state_dict(reference.state_dict())
    tokens, noise = torch.randn(2, 13, 8), torch.randn(2, 8, 8)
    with torch.no_grad():
        base = reference(tokens, noise=noise)
        sharp = mesh(tokens, noise=noise)
    assert not torch.allclose(base[:, 1:], sharp[:, 1:])
    torch.testing.assert_close(base[:, :1], sharp[:, :1])
    assert mesh.last_transport_residual.shape == (2, 2)
    assert mesh.last_transport_residual.max() < 0.01


def test_houba_depletion_leaves_first_slot_unchanged():
    torch.manual_seed(3)
    constructor = dict(num_slots=8, dim=8, heads=2, iters=2)
    reference = PathologyRoutingReader(**constructor, arm="B4").eval()
    depleted = PathologyRoutingReader(**constructor, arm="B5").eval()
    depleted.load_state_dict(reference.state_dict())
    tokens, noise = torch.randn(2, 9, 8), torch.randn(2, 8, 8)
    with torch.no_grad():
        base = reference(tokens, noise=noise)
        alternative = depleted(tokens, noise=noise)
    torch.testing.assert_close(base[:, :2], alternative[:, :2])
    assert not torch.allclose(base[:, 2:], alternative[:, 2:])

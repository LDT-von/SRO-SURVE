"""Verify fold-fitted soft routing masks and checkpoint reconstruction."""

import pytest
import torch

from research_models.sro_surv.routing_priors import fit_routing_prior, restore_routing_prior


class TrainingBags:
    def __init__(self):
        generator = torch.Generator().manual_seed(29)
        self.patches = {
            f"train-{i}": torch.randn(8 + 2 * i, 12, generator=generator)
            for i in range(10)
        }
        self.manifest = {
            "patients": {
                **{
                    pid: {"time": i + 1, "censor": i % 2}
                    for i, pid in enumerate(self.patches)
                },
                "validation": {"time": 5.5, "censor": 0},
            },
        }
        self.calls = []

    def load(self, pid):
        self.calls.append(pid)
        return self.patches[pid], []


@pytest.mark.parametrize("arm", ["B8", "B9", "B10", "B11"])
def test_training_fold_prior_restores_and_ignores_padding(arm):
    store = TrainingBags()
    train = tuple(store.patches)
    state = torch.random.get_rng_state()
    prior = fit_routing_prior(arm, store, train, torch.tensor([3.5, 7.5]), device="cpu")
    assert list(train) == store.calls
    assert torch.equal(state, torch.random.get_rng_state())

    x = torch.randn(2, 5, 12, generator=torch.Generator().manual_seed(81))
    valid = torch.arange(5)[None, :] < torch.tensor([1, 4])[:, None]
    with torch.no_grad():
        weights = prior(x, valid)
        restored = restore_routing_prior(arm, prior.state_dict())(x, valid)
        padded = prior(
            torch.cat((x, torch.full((2, 9, 12), float("nan"))), dim=1),
            torch.cat((valid, torch.zeros(2, 9, dtype=torch.bool)), dim=1),
        )

    assert weights.shape == (2, 7, 5)
    assert torch.isfinite(weights).all()
    assert torch.count_nonzero(padded[:, :, 5:]) == 0
    assert torch.count_nonzero(weights.transpose(1, 2)[~valid]) == 0
    assert (weights.transpose(1, 2)[valid] > 0).all()
    torch.testing.assert_close(weights, restored, atol=0, rtol=0)
    torch.testing.assert_close(weights, padded[:, :, :5], atol=1e-6, rtol=1e-5)

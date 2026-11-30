"""Training-fold priors for pathology routing arms B8 through B11.

The inputs here are frozen patch encoder features, upstream of the shared SlotSPE
projection. Patient-specific EM adjusts a fixed, train-fitted mixture using
only that patient's patches. No outcome is needed by a fitted prior at inference.
"""

import math

import torch
from torch import Tensor, nn
from torch.nn import functional as F

from research_models.common_private_synergy.components.losses import discrete_hazard_nll


ROUTING_PRIOR_CONFIG = {
    "train_patches_per_patient": 64,
    "pca_dimensions": 32,
    "kmeans_iterations": 12,
    "patient_em_iterations": 3,
    "patient_em_prior_count": 2.0,
    "patient_em_uniform_mass": 0.001,
    "gaussian_variance_floor": 0.05,
    "risk_temperature": 0.2,
    "risk_epochs": 20,
    "risk_learning_rate": 0.02,
    "vib_dimensions": 16,
    "vib_epochs": 30,
    "vib_learning_rate": 0.01,
    "vib_kl_weight": 0.001,
    "vib_gmm_iterations": 8,
}
_PRIOR_ARMS = frozenset(("B8", "B9", "B10", "B11"))


def _project(features, mean, basis):
    return (F.normalize(features.float(), dim=-1) - mean) @ basis


def _gaussian_responsibilities(features, means, variance, mixture):
    """Apply diagonal Gaussian likelihoods without a [batch, patch, slot, dim] tensor."""
    inv = variance.reciprocal()
    difference = (
        features.square() @ inv.transpose(-1, -2)
        - 2.0 * (features @ (means * inv).transpose(-1, -2))
        + (means.square() * inv).sum(dim=-1).unsqueeze(-2)
    ).clamp_min_(0.0)
    log_density = -0.5 * (difference + variance.log().sum(dim=-1).unsqueeze(-2))
    return (log_density + mixture.log().unsqueeze(-2)).softmax(dim=-1)


def _fit_em(features, valid_mask, means, variance, mixture, *, iterations, prior_count):
    good = valid_mask.unsqueeze(-1)
    counts_prior = prior_count * (mixture * means.shape[-2])
    means_prior = means * counts_prior.unsqueeze(-1)
    moments_prior = (variance + means.square()) * counts_prior.unsqueeze(-1)
    for _ in range(iterations):
        weights = _gaussian_responsibilities(features, means, variance, mixture)
        weights = weights.masked_fill(~good, 0.0)
        counts = weights.sum(dim=-2) + counts_prior
        weighted = weights.transpose(-2, -1)
        means = (weighted @ features + means_prior) / counts.unsqueeze(-1)
        moments = (weighted @ features.square() + moments_prior) / counts.unsqueeze(-1)
        variance = (moments - means.square()).clamp_min(ROUTING_PRIOR_CONFIG["gaussian_variance_floor"])
        mixture = counts / counts.sum(dim=-1, keepdim=True)
    return means, variance, mixture


class FittedRoutingPrior(nn.Module):
    """A checkpointable mask provider on raw UNI features.

    Fits are fixed across model training. Validation and training forward calls
    run the same within-patient EM procedure using the current input bag.
    """

    def __init__(
        self,
        *,
        patch_mean: Tensor,
        patch_basis: Tensor,
        centers: Tensor,
        variance: Tensor,
        mixture: Tensor,
        risk_prototypes: Tensor,
        latent_weight: Tensor,
        latent_bias: Tensor,
    ):
        super().__init__()
        self.register_buffer("patch_mean", patch_mean.detach())
        self.register_buffer("patch_basis", patch_basis.detach())
        self.register_buffer("centers", centers.detach())
        self.register_buffer("variance", variance.detach())
        self.register_buffer("mixture", mixture.detach())
        self.register_buffer("risk_prototypes", risk_prototypes.detach())
        self.register_buffer("latent_weight", latent_weight.detach())
        self.register_buffer("latent_bias", latent_bias.detach())

    @torch.no_grad()
    def forward(self, raw_features, valid_mask):
        if raw_features.ndim != 3 or raw_features.shape[-1] != self.patch_mean.numel():
            raise ValueError("routing prior expects [batch, patch, UNI dimensions]")
        if valid_mask.shape != raw_features.shape[:2] or valid_mask.dtype != torch.bool:
            raise ValueError("routing prior expects a boolean patch mask")
        with torch.autocast(raw_features.device.type, enabled=False):
            x = _project(raw_features.masked_fill(~valid_mask.unsqueeze(-1), 0), self.patch_mean, self.patch_basis)
            if self.latent_weight.numel():
                x = F.linear(x, self.latent_weight, self.latent_bias)
            x = x.masked_fill(~valid_mask.unsqueeze(-1), 0)
            means, variance, mixture = _fit_em(
                x, valid_mask, self.centers, self.variance, self.mixture,
                iterations=ROUTING_PRIOR_CONFIG["patient_em_iterations"],
                prior_count=ROUTING_PRIOR_CONFIG["patient_em_prior_count"],
            )
            membership = _gaussian_responsibilities(x, means, variance, mixture)
            uniform = ROUTING_PRIOR_CONFIG["patient_em_uniform_mass"]
            membership = membership * (1.0 - uniform) + uniform / self.centers.shape[0]
            if self.risk_prototypes.numel():
                affinity = F.normalize(x, dim=-1) @ self.risk_prototypes.T
                # Scale the geometric memberships by the strongest supervised
                # prototype match. All valid patches retain positive weight.
                strongest = affinity.amax(dim=-1, keepdim=True)
                membership = membership * (0.625 + 0.375 * strongest)
            return membership.masked_fill(~valid_mask.unsqueeze(-1), 0).transpose(1, 2)


def restore_routing_prior(arm, state_dict):
    """Construct a prior from the stripped routing_prior.* checkpoint buffers."""
    if arm not in _PRIOR_ARMS:
        if state_dict:
            raise ValueError(f"unexpected routing prior for {arm}")
        return None
    if not state_dict:
        raise ValueError(f"{arm} requires its fitted routing prior in the checkpoint")
    prior = FittedRoutingPrior(**state_dict)
    if bool(prior.risk_prototypes.numel()) != (arm == "B9"):
        raise ValueError("routing prior risk prototype buffers do not match experiment arm")
    if bool(prior.latent_weight.numel()) != (arm == "B10"):
        raise ValueError("routing prior latent projection buffers do not match experiment arm")
    return prior


def _collect_training_bags(store, train_ids, seed):
    budget = ROUTING_PRIOR_CONFIG["train_patches_per_patient"]
    generator = torch.Generator().manual_seed(seed)
    bags, lengths = [], []
    for pid in train_ids:
        patches, _ = store.load(pid)
        if patches.ndim != 2 or not len(patches):
            raise ValueError("routing prior fit requires nonempty training patch bags")
        count = min(len(patches), budget)
        if count < len(patches):
            index = torch.randperm(len(patches), generator=generator)[:count]
            patches = patches[index]
        bags.append(F.pad(patches.float(), (0, 0, 0, budget - count)))
        lengths.append(count)
    finite = torch.stack(bags)
    if not torch.isfinite(finite).all():
        raise ValueError("routing prior fit requires finite training patch features")
    return finite, torch.arange(budget)[None, :] < torch.tensor(lengths)[:, None]


def _training_projection(bags, valid):
    patches = F.normalize(bags[valid], dim=-1)
    mean = patches.mean(dim=0)
    centered = patches - mean
    dimensions = min(ROUTING_PRIOR_CONFIG["pca_dimensions"], len(patches), patches.shape[1])
    _, basis = torch.linalg.eigh(centered.T @ centered / len(patches))
    basis = basis[:, -dimensions:].contiguous()
    projected = centered @ basis
    # Use one train-only scale per retained coordinate. A fifth of the maximum
    # standard deviation bounds whitening of uninformative dimensions.
    scale = projected.std(dim=0, unbiased=False)
    scale = scale.clamp_min((0.2 * scale.max()).clamp_min(1e-5))
    return mean, basis / scale


def _centroids(points, slots, generator):
    # k-means++ followed by a bounded number of vectorized Lloyd steps.
    norms = points.square().sum(dim=1)
    first = torch.randint(len(points), (1,), device=points.device, generator=generator)
    centers = [points[first].squeeze(0)]
    nearest = (points - centers[0]).square().sum(dim=1)
    for _ in range(1, slots):
        index = torch.multinomial(nearest.clamp_min(1e-8), 1, generator=generator)
        centers.append(points[index].squeeze(0))
        nearest = torch.minimum(nearest, (points - centers[-1]).square().sum(dim=1))
    centers = torch.stack(centers)
    for _ in range(ROUTING_PRIOR_CONFIG["kmeans_iterations"]):
        distance = norms[:, None] - 2.0 * (points @ centers.T) + centers.square().sum(dim=1)
        membership = F.one_hot(distance.argmin(dim=1), num_classes=slots).to(points.dtype)
        counts = membership.sum(dim=0)
        updated = (membership.T @ points) / counts.clamp_min(1).unsqueeze(-1)
        centers = torch.where(counts[:, None] > 0, updated, centers)
    variance = points.var(dim=0, unbiased=False).clamp_min(ROUTING_PRIOR_CONFIG["gaussian_variance_floor"])
    return centers, variance.expand_as(centers).clone(), points.new_full((slots,), 1.0 / slots)


def _training_labels(store, train_ids, boundaries, device):
    rows = store.manifest["patients"]
    times = torch.tensor([rows[i]["time"] for i in train_ids], dtype=boundaries.dtype, device=device)
    event = torch.tensor([rows[i]["censor"] == 0 for i in train_ids], dtype=torch.bool, device=device)
    completed = torch.searchsorted(boundaries.contiguous().to(device), times, right=True)
    return completed.long(), event


def _fit_risk_prototypes(bags, valid, completed, event, bins):
    _, classes = torch.unique(completed + (~event).long() * bins, return_inverse=True)
    levels = int(classes.max().item()) + 1
    x = F.normalize(bags, dim=-1)
    mean = (x * valid.unsqueeze(-1)).sum(dim=1) / valid.sum(dim=1, keepdim=True)
    assignment = F.one_hot(classes, num_classes=levels).to(x.dtype)
    start = F.normalize(assignment.T @ mean, dim=-1)
    prototypes = nn.Parameter(start)
    optimizer = torch.optim.Adam([prototypes], lr=ROUTING_PRIOR_CONFIG["risk_learning_rate"])
    temperature = ROUTING_PRIOR_CONFIG["risk_temperature"]
    with torch.enable_grad():
        for _ in range(ROUTING_PRIOR_CONFIG["risk_epochs"]):
            scores = (x @ F.normalize(prototypes, dim=-1).T) / temperature
            bag_scores = scores.masked_fill(~valid.unsqueeze(-1), -torch.inf).logsumexp(dim=1)
            loss = F.cross_entropy(bag_scores, classes)
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            optimizer.step()
    return F.normalize(prototypes.detach(), dim=-1)


def _fit_survival_latent(bags, valid, completed, events, bins, generator):
    pooled = (bags * valid.unsqueeze(-1)).sum(dim=1) / valid.sum(dim=1, keepdim=True)
    width = pooled.shape[-1]
    depth = min(ROUTING_PRIOR_CONFIG["vib_dimensions"], width)
    # Linear means make encoding a mean of patches compatible with patchwise
    # application of the same map: f(mean(x)) = mean(f(x)).
    mean_weight = nn.Parameter(torch.randn(
        depth, width, generator=generator, device=pooled.device,
    ) / math.sqrt(width))
    mean_bias = nn.Parameter(pooled.new_zeros(depth))
    variance_weight = nn.Parameter(pooled.new_zeros(depth, width))
    variance_bias = nn.Parameter(pooled.new_full((depth,), -2.0))
    hazard_weight = nn.Parameter(torch.randn(
        bins, depth, generator=generator, device=pooled.device,
    ) / math.sqrt(depth))
    hazard_bias = nn.Parameter(pooled.new_zeros(bins))
    parameters = [mean_weight, mean_bias, variance_weight, variance_bias, hazard_weight, hazard_bias]
    optimizer = torch.optim.Adam(parameters, lr=ROUTING_PRIOR_CONFIG["vib_learning_rate"])
    with torch.enable_grad():
        for _ in range(ROUTING_PRIOR_CONFIG["vib_epochs"]):
            mean = F.linear(pooled, mean_weight, mean_bias)
            log_variance = F.linear(pooled, variance_weight, variance_bias).clamp(-8.0, 3.0)
            noise = torch.randn(mean.shape, generator=generator, device=mean.device)
            sample = mean + noise * (0.5 * log_variance).exp()
            logits = F.linear(sample, hazard_weight, hazard_bias)
            likelihood = discrete_hazard_nll(logits, completed, events)
            kl = 0.5 * (mean.square() + log_variance.exp() - 1.0 - log_variance).sum(dim=-1).mean()
            loss = likelihood + ROUTING_PRIOR_CONFIG["vib_kl_weight"] * kl
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            optimizer.step()
    posterior_means = F.linear(pooled, mean_weight.detach(), mean_bias.detach())
    return posterior_means, mean_weight.detach(), mean_bias.detach()


def fit_routing_prior(arm, store, train_ids, boundaries, *, device, seed=3, slots=7):
    """Fit once from the provided training partition and return a frozen module."""
    if arm not in _PRIOR_ARMS:
        return None
    train_ids = tuple(train_ids)
    if slots < 1 or not train_ids or len(train_ids) != len(set(train_ids)):
        raise ValueError("routing prior requires unique training patients and positive slot count")
    cpu_bags, cpu_valid = _collect_training_bags(store, train_ids, seed)
    device = torch.device(device)
    generator = torch.Generator(device=device).manual_seed(seed)
    bags = cpu_bags.to(device)
    valid = cpu_valid.to(device)
    with torch.autocast(device.type, enabled=False):
        patch_mean, patch_basis = _training_projection(bags, valid)
        projected = _project(bags, patch_mean, patch_basis)
        risk_prototypes = projected.new_empty(0)
        latent_weight = projected.new_empty(0)
        latent_bias = projected.new_empty(0)
        if arm in ("B9", "B10"):
            completed, event = _training_labels(store, train_ids, boundaries, device)
            bins = len(boundaries) + 1
        if arm == "B10":
            latent, latent_weight, latent_bias = _fit_survival_latent(
                projected, valid, completed, event, bins, generator,
            )
            centers, variance, mixture = _centroids(latent, slots, generator)
            centers, variance, mixture = _fit_em(
                latent, torch.ones(len(latent), dtype=torch.bool, device=device),
                centers, variance, mixture,
                iterations=ROUTING_PRIOR_CONFIG["vib_gmm_iterations"],
                prior_count=0.5,
            )
        else:
            centers, variance, mixture = _centroids(projected[valid], slots, generator)
        if arm == "B9":
            risk_prototypes = _fit_risk_prototypes(projected, valid, completed, event, bins)
    return FittedRoutingPrior(
        patch_mean=patch_mean, patch_basis=patch_basis,
        centers=centers, variance=variance, mixture=mixture,
        risk_prototypes=risk_prototypes, latent_weight=latent_weight, latent_bias=latent_bias,
    )

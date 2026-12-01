"""Native SlotSPE encoders with all-slot risks and WSI-only imputation."""

from dataclasses import dataclass, field
import math
from pathlib import Path
from typing import Optional

import torch
from torch import Tensor, nn
from torch.nn import functional as F

from slotspe_proof.model import load_source
from slotspe_proof.slot_diversity_losses import slot_read_overlap_loss
from third_party.SlotSPE.models.slot_attention import MultiHeadSlotAttention

from .slot_pool import SlotRiskPooling


_NATIVE_ROOT = Path(__file__).resolve().parents[2] / "third_party" / "SlotSPE"
EXPERIMENT_ARMS = tuple(f"A{i}" for i in range(4)) + tuple(f"B{i}" for i in range(12))
VALUE_INTERVAL_ARMS = ("value_interval_read", "value_interval")


class _SlotReader(MultiHeadSlotAttention):
    """Native recurrent update with optional padding and read supervision."""

    def forward(self, inputs, valid_mask=None, *, on_read=None, noise=None,
                on_step=None, global_read=False):
        batch, _, width = inputs.shape
        if noise is None:
            noise = torch.randn(
                batch, self.num_slots, width, device=inputs.device, dtype=inputs.dtype
            )
        if global_read:
            from .pathology_routing import uniform_recurrent_read

            return uniform_recurrent_read(self, inputs, valid_mask, noise, on_read, on_step)
        slots = self.slots_mu + self.slots_logsigma.exp() * noise
        normalized = self.norm_input(inputs)
        keys = self.split_heads(self.to_k(normalized))
        values = self.split_heads(self.to_v(normalized))
        if on_step is not None:
            groups = torch.arange(self.num_slots, device=inputs.device).expand(batch, -1)
        for index in range(self.iters):
            previous = slots
            queries = self.split_heads(self.to_q(self.norm_slots(slots)))
            logits = torch.einsum("bhkd,bhnd->bhkn", queries, keys) * self.scale
            weights = logits.softmax(dim=-2) + self.eps
            if valid_mask is not None:
                weights = weights.masked_fill(~valid_mask[:, None, None, :], 0.0)
            weights = F.normalize(weights, p=1, dim=-1)
            if on_read is not None:
                on_read(index + 1, weights)
            updates = torch.einsum("bhnd,bhkn->bhkd", values, weights)
            updates = self.combine_heads(self.merge_heads(updates))
            slots = self.gru(
                updates.reshape(-1, width), previous.reshape(-1, width)
            ).reshape(batch, self.num_slots, width)
            slots = slots + self.mlp(self.norm_pre_ff(slots))
            if on_step is not None:
                on_step(index + 1, weights, updates, slots, groups)
        return slots


@dataclass
class SlotSPEPrediction:
    logits: Tensor
    pathology_logits: Tensor
    missing_logits: Optional[Tensor] = None
    unattenuated_missing_logits: Optional[Tensor] = None
    reconstructed_pathways: Optional[Tensor] = None
    reconstruction_loss: Optional[Tensor] = None
    read_penalties: dict[str, Tensor] = field(default_factory=dict)
    pool_weights: dict[str, Tensor] = field(default_factory=dict)
    reconstruction_terms: dict[str, Tensor] = field(default_factory=dict)
    pathology_representation_penalty: Optional[Tensor] = None


class ReconstructedSlotSPE(nn.Module):
    """Discrete hazard model for paired WSI/RNA or WSI with unavailable RNA.

    Pass a sequence of raw pathway inputs to use measured RNA. During paired
    training the reconstruction loss includes pathology self-reconstruction,
    omics self-reconstruction and WSI-to-omics reconstruction. Use
    compute_missing for simulated missing predictions and omics=None for
    WSI-only inference.
    """

    def __init__(
        self, patch_dim, pathway_sizes, *, width=256, slots=8, iterations=10,
        bins=4, pooling="temporal", uniform_mass=0.2, read_rounds=None,
        sro_margin=0.9, missing_weight_init=0.25, self_reconstruction=True,
        experiment_arm=None, routing_prior=None, routing_seed=3,
        value_interval_gap=0.05, value_interval_scale=1.0, match_native_slot_rng=False,
    ):
        super().__init__()
        self.pathway_sizes = tuple(pathway_sizes)
        sizes = (patch_dim, width, slots, iterations, bins, *self.pathway_sizes)
        if not self.pathway_sizes or any(type(size) is not int or size < 1 for size in sizes):
            raise ValueError("model dimensions and pathway sizes must be positive integers")
        if width % 8:
            raise ValueError("width must be divisible by the eight native attention heads")
        if not 0.0 <= sro_margin < 1.0:
            raise ValueError("sro_margin must be in [0, 1)")
        if not 0.0 < missing_weight_init < 1.0:
            raise ValueError("missing_weight_init must be in (0, 1)")
        rounds = tuple(range(1, iterations + 1)) if read_rounds is None else tuple(read_rounds)
        if len(set(rounds)) != len(rounds) or any(
            type(step) is not int or not 1 <= step <= iterations for step in rounds
        ):
            raise ValueError("read_rounds must contain unique one-based iteration indices")
        self.read_rounds = frozenset(rounds)
        self.sro_margin = sro_margin
        self.patch_dim = patch_dim
        self.self_reconstruction = self_reconstruction

        native = load_source(_NATIVE_ROOT).modules
        encoder = native["models.omics_encoder"]
        transformer = native["models.transformer"]
        self.patch_encoder = encoder.WSI_Mlp(dim_in=patch_dim, feat_dim=width)
        self.omics_encoder = nn.ModuleList(
            nn.Sequential(encoder.SNN_Block(size, width), encoder.SNN_Block(width, width))
            for size in self.pathway_sizes
        )
        if experiment_arm is not None and experiment_arm not in (*EXPERIMENT_ARMS, *VALUE_INTERVAL_ARMS):
            raise ValueError(f"unknown pathology experiment arm: {experiment_arm}")
        if experiment_arm is not None and slots != 8:
            raise ValueError("the pathology experiment requires eight slot positions")
        self.experiment_arm = experiment_arm
        self.routing_prior = routing_prior
        self.match_native_slot_rng = match_native_slot_rng
        self.uses_value_intervals = experiment_arm in VALUE_INTERVAL_ARMS
        self.uses_routing_reader = experiment_arm in EXPERIMENT_ARMS and experiment_arm not in ("A0", "A1", "A2")
        if self.uses_value_intervals:
            from .value_interval_reader import ValueIntervalReader

            self.pathology_reader = ValueIntervalReader(
                slots, width, heads=8, iters=iterations, gap=value_interval_gap, scale=value_interval_scale
            )
        elif self.uses_routing_reader:
            from .pathology_routing import PathologyRoutingReader

            self.pathology_reader = PathologyRoutingReader(
                slots, width, heads=8, iters=iterations, arm=experiment_arm, seed=routing_seed
            )
        else:
            self.pathology_reader = _SlotReader(slots, width, heads=8, iters=iterations)
        self.omics_reader = _SlotReader(slots, width, heads=8, iters=iterations)
        self.pathology_self_attention = transformer.Transformer(dim=width)
        self.omics_self_attention = transformer.Transformer(dim=width)
        self.cross_attention = transformer.IterativeCrossAttTransformer(dim=width)
        reconstruction_head = native["models.SlotSPE"].ReconstructionHead
        self.reconstruction_head = reconstruction_head(
            width, mode="range_init", num_queries=len(self.pathway_sizes)
        )
        self.cross_risk = nn.Linear(width, bins, bias=False)
        self.pathology_pool = SlotRiskPooling(
            width, bins, slots, mode=pooling, uniform_mass=uniform_mass
        )
        self.omics_pool = SlotRiskPooling(
            width, bins, slots, mode=pooling, uniform_mass=uniform_mass
        )
        self.bias = nn.Parameter(torch.zeros(bins))
        gate = math.log(missing_weight_init / (1.0 - missing_weight_init))
        self.missing_gate_logits = nn.Parameter(torch.full((bins,), gate))
        if self_reconstruction:
            self.pathology_reconstruction_head = reconstruction_head(width, mode="wsi_patches")
            self.omics_reconstruction_head = reconstruction_head(
                width, mode="range_init", num_queries=len(self.pathway_sizes)
            )

        if experiment_arm == "B11":
            self.local_risk_residual = nn.Sequential(
                nn.Linear(width, width, bias=False), nn.GELU(), nn.Linear(width, bins, bias=False)
            )

    def _read(self, reader, tokens, collect_sro, mask=None, *, noise=None, on_read=None, **options):
        if not collect_sro or not self.read_rounds:
            return reader(tokens, mask, noise=noise, on_read=on_read, **options), None

        valid = mask if mask is not None else torch.ones(
            tokens.shape[:2], dtype=torch.bool, device=tokens.device
        )
        penalties = []

        def record(step, weights):
            if on_read is not None:
                on_read(step, weights)
            if step in self.read_rounds:
                penalty, _ = slot_read_overlap_loss(weights, valid, self.sro_margin)
                penalties.append(penalty)

        slots = reader(tokens, mask, on_read=record, noise=noise, **options)
        return slots, torch.stack(penalties).mean()

    def _read_pathology(self, patches, patch_tokens, patch_mask, collect_sro, on_read,
                        on_step, global_read):
        options = {"global_read": True} if global_read else {}
        if self.uses_value_intervals:
            if self.match_native_slot_rng:
                # Preserve the downstream RNG stream in matched experiments.
                # Both interval arms use their shared μ as initial state.
                torch.randn(patch_tokens.size(0), self.pathology_reader.num_slots, patch_tokens.size(2),
                            device=patch_tokens.device, dtype=patch_tokens.dtype)
            options["protect"] = self.experiment_arm == "value_interval"
            if on_step is not None:
                def record(step, weights, updates, _candidate, states, groups, _axis):
                    per_head = weights[:, None].expand(-1, self.pathology_reader.heads, -1, -1)
                    on_step(step, per_head, updates, states, groups)

                options["on_step"] = record
        elif on_step is not None:
            options["on_step"] = on_step
        if self.uses_routing_reader and not global_read:
            valid = patch_mask
            if valid is None:
                valid = torch.ones(patches.shape[:2], dtype=torch.bool, device=patches.device)
            prior = self.routing_prior(patches, valid) if self.routing_prior is not None else None
            options.update(raw_features=patches, prior=prior)
        return self._read(
            self.pathology_reader, patch_tokens, collect_sro, patch_mask, on_read=on_read, **options
        )

    def _encode_omics(self, omics, batch):
        if len(omics) != len(self.pathway_sizes):
            raise ValueError("supply one RNA tensor per configured pathway")
        pathways = []
        for values, size, encoder in zip(omics, self.pathway_sizes, self.omics_encoder):
            if values.shape != (batch, size):
                raise ValueError("each RNA pathway must have shape [B, pathway_size]")
            pathways.append(encoder(values))
        return torch.stack(pathways, dim=1)

    def _omics_risk(self, pathology_slots, omics_slots):
        omics_risk, weights = self.omics_pool(self.omics_self_attention(omics_slots))
        joint_slots = self.cross_attention(pathology_slots, omics_slots)
        return omics_risk + self.cross_risk(joint_slots.mean(dim=1)), weights

    def _reconstruct_omics(self, patch_tokens, patch_mask):
        slots_from_wsi = self.omics_reader(patch_tokens, patch_mask)
        # Native range_init reads only the batch size from its first input.
        return self.reconstruction_head(patch_tokens, slots_from_wsi)

    def forward(
        self, patches, omics=None, patch_mask=None, *, compute_missing=False,
        collect_sro=False, pathology_on_read=None, pathology_on_slots=None, pathology_on_step=None,
        pathology_intervention=None,
    ):
        if patches.ndim != 3 or patches.shape[2] != self.patch_dim or min(patches.shape[:2]) < 1:
            raise ValueError("patches must have shape [B, N, patch_dim] with nonempty bags")
        if patch_mask is not None:
            if (patch_mask.shape != patches.shape[:2] or patch_mask.dtype != torch.bool
                    or patch_mask.device != patches.device):
                raise ValueError("patch_mask must be boolean [B, N] on the patch device")
            if not bool(patch_mask.any(dim=-1).all()):
                raise ValueError("every patient must have at least one valid patch")
            patches = patches.masked_fill(~patch_mask.unsqueeze(-1), 0)

        patch_tokens = self.patch_encoder(patches)
        global_read = pathology_intervention == "global_read" or (
            self.uses_value_intervals and pathology_intervention == "global"
        )
        pathology_slots, path_penalty = self._read_pathology(
            patches, patch_tokens, patch_mask, collect_sro, pathology_on_read,
            pathology_on_step, global_read,
        )
        if pathology_on_slots is not None:
            pathology_on_slots(pathology_slots)
        representation_penalty = None
        if self.experiment_arm == "A2" and self.training:
            slot_directions = F.normalize(pathology_slots, dim=-1)
            cosine = slot_directions @ slot_directions.transpose(-2, -1)
            pairs = torch.triu_indices(cosine.shape[-1], cosine.shape[-1], 1, device=cosine.device)
            representation_penalty = ((cosine[:, pairs[0], pairs[1]] - 0.90) / 0.10).relu().square().mean()

        if pathology_intervention == "mean":
            pathology_slots = pathology_slots.mean(dim=1, keepdim=True).expand_as(pathology_slots)
        elif pathology_intervention == "global" and not global_read:
            if not self.experiment_arm or not self.experiment_arm.startswith("B"):
                raise ValueError("global replacement requires an explicit global pathology slot")
            pathology_slots = pathology_slots[:, :1].expand_as(pathology_slots)
        elif pathology_intervention is not None and not global_read and (
            pathology_intervention != "no_residual" or self.experiment_arm != "B11"
        ):
            raise ValueError(f"unsupported pathology intervention: {pathology_intervention}")

        risk_slots = pathology_slots
        residual = 0.0
        if self.experiment_arm == "B11":
            global_slot = pathology_slots[:, :1]
            risk_slots = global_slot.expand_as(pathology_slots)
            if pathology_intervention != "no_residual":
                residual = self.local_risk_residual(pathology_slots[:, 1:] - global_slot).mean(dim=1)
        path_risk, path_weights = self.pathology_pool(
            self.pathology_self_attention(risk_slots)
        )
        pathology_logits = self.bias + path_risk + residual
        result = SlotSPEPrediction(
            logits=pathology_logits,
            pathology_logits=pathology_logits,
            pool_weights={"pathology": path_weights},
            pathology_representation_penalty=representation_penalty,
        )
        if path_penalty is not None:
            result.read_penalties["pathology"] = path_penalty

        # Use the same initial omics queries for measured and reconstructed
        # pathway embeddings in a paired forward.
        noise = torch.randn_like(pathology_slots)
        if omics is None or compute_missing:
            result.reconstructed_pathways = self._reconstruct_omics(patch_tokens, patch_mask)
            imputed_slots = self.omics_reader(result.reconstructed_pathways, noise=noise)
            imputed_risk, result.pool_weights["reconstructed_omics"] = self._omics_risk(
                risk_slots, imputed_slots
            )
            result.unattenuated_missing_logits = result.pathology_logits + imputed_risk
            result.missing_logits = (
                result.pathology_logits + self.missing_gate_logits.sigmoid() * imputed_risk
            )

        if omics is None:
            result.logits = result.missing_logits
        else:
            omics_tokens = self._encode_omics(omics, patches.shape[0])
            omics_slots, omics_penalty = self._read(
                self.omics_reader, omics_tokens, collect_sro, noise=noise
            )
            if omics_penalty is not None:
                result.read_penalties["omics"] = omics_penalty
            measured_risk, result.pool_weights["omics"] = self._omics_risk(risk_slots, omics_slots)
            result.logits = result.pathology_logits + measured_risk
            reconstruct_self = self.training and self.self_reconstruction
            if compute_missing or reconstruct_self:
                if result.reconstructed_pathways is None:
                    result.reconstructed_pathways = self._reconstruct_omics(patch_tokens, patch_mask)
                target_omics = omics_tokens.detach()
                terms = result.reconstruction_terms
                terms["wsi_to_omics_MSE"] = F.mse_loss(result.reconstructed_pathways, target_omics)
                if reconstruct_self:
                    pathology_recon = self.pathology_reconstruction_head(patch_tokens, pathology_slots)
                    similarity = F.cosine_similarity(
                        F.normalize(pathology_recon, dim=-1), F.normalize(patch_tokens, dim=-1), dim=-1
                    )
                    if patch_mask is not None:
                        similarity = similarity[patch_mask]
                    terms["pathology_self_cosine_loss"] = 1.0 - similarity.mean()
                    omics_recon = self.omics_reconstruction_head(omics_tokens, omics_slots)
                    terms["omics_self_MSE"] = F.mse_loss(omics_recon, target_omics)
                result.reconstruction_loss = sum(terms.values())
        return result

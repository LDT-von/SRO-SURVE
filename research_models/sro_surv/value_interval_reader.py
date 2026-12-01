"""Patient-defined value intervals inside the recurrent pathology slot update."""

import math

import torch
from torch.nn import functional as F

from third_party.SlotSPE.models.slot_attention import MultiHeadSlotAttention


class ValueIntervalReader(MultiHeadSlotAttention):
    """Read disjoint value intervals and preserve one measured coordinate per step.

    The K positions use balanced copies of populated intervals so the original
    fixed-width survival head can consume them. Group labels identify copies.
    """

    def __init__(self, num_slots, dim, *, heads, iters, gap=0.05, scale=1.0):
        if dim < 2 or not math.isfinite(gap) or gap < 0:
            raise ValueError("use width >= 2 and a finite nonnegative interval gap")
        if not math.isfinite(scale) or scale <= 0:
            raise ValueError("the value scale must be finite and positive")
        super().__init__(num_slots, dim, heads=heads, iters=iters)
        self.heads = heads
        self.gap = gap
        self.value_scale = scale

    @torch.no_grad()
    def _partition(self, values, valid):
        # Ties in feature range use the first feature. Ties in gap size use the
        # lower cut. Equal-valued patches always land on the same side.
        high = values.masked_fill(~valid[..., None], -torch.inf).amax(1)
        low = values.masked_fill(~valid[..., None], torch.inf).amin(1)
        axis = (high - low).argmax(-1)
        positions = torch.arange(self.num_slots, device=values.device)
        supports, groups = [], []
        for v, mask, dim in zip(values, valid, axis):
            score = v.index_select(-1, dim.reshape(1)).squeeze(-1).contiguous()
            ordered = score[mask].sort().values
            gaps = ordered.diff()
            candidates = (gaps > self.gap).nonzero(as_tuple=True)[0]
            by_size = gaps[candidates].argsort(descending=True, stable=True)
            cuts = ordered[candidates[by_size[: self.num_slots - 1]].sort().values]
            membership = torch.bucketize(score, cuts)
            group = positions * (cuts.numel() + 1) // self.num_slots
            supports.append((group[:, None] == membership) & mask)
            groups.append(group)
        return torch.stack(supports), torch.stack(groups), axis

    def _write(self, hidden, updates, center, axis, value_range):
        # Keep the GRU direction in the perpendicular subspace. The fallback
        # is common to all rows in a patient, including duplicate rows.
        index = axis[:, None, None].expand(*hidden.shape[:2], 1)
        perpendicular = hidden.scatter(-1, index, 0.0)
        norm = torch.linalg.vector_norm(perpendicular, dim=-1, keepdim=True)
        eps = torch.finfo(hidden.dtype).eps
        fallback = F.one_hot((axis + 1) % self.dim, self.dim).to(hidden.dtype)
        unit = torch.where(norm > eps, perpendicular / norm.clamp_min(eps), fallback[:, None])
        coordinate = (updates - center).gather(-1, index)
        z = 0.8 * coordinate / (self.value_scale + value_range)
        return math.sqrt(self.dim) * (unit * (1 - z.square()).sqrt()).scatter(-1, index, z)

    def forward(self, inputs, valid_mask=None, *, on_read=None, noise=None,
                on_step=None, global_read=False, protect=True):
        batch, patches, width = inputs.shape
        if valid_mask is None:
            valid_mask = torch.ones((batch, patches), dtype=torch.bool, device=inputs.device)
        if (valid_mask.shape != inputs.shape[:2] or valid_mask.dtype != torch.bool
                or not valid_mask.any(-1).all()):
            raise ValueError("each patient needs at least one valid patch and a boolean [B,N] mask")
        slots = self.slots_mu.expand(batch, self.num_slots, width)
        if noise is not None:
            if (noise.shape not in ((batch, 1, width), slots.shape)
                    or not torch.equal(noise, noise[:, :1].expand_as(noise))):
                raise ValueError("value intervals accept only a common initial noise per patient")
            slots = slots + self.slots_logsigma.exp() * noise[:, :1]

        normalized = self.norm_input(inputs.masked_fill(~valid_mask[..., None], 0))
        keys = self.split_heads(self.to_k(normalized))
        # One attention row shared by heads makes affine head fusion commute
        # with the weighted mean. Partition exactly the values sent to GRU.
        values = self.combine_heads(self.to_v(normalized))
        mass = valid_mask.to(values.dtype) / valid_mask.sum(-1, keepdim=True)
        center = mass[:, None] @ values
        if global_read:
            # The global control must not learn which feature varied most.
            # A bag containing only its global mean would tie on all axes.
            axis = torch.zeros(batch, device=inputs.device, dtype=torch.long)
            groups = axis[:, None].expand(-1, self.num_slots)
            value_range = values.new_zeros(batch, 1, 1)
        else:
            support, groups, axis = self._partition(values, valid_mask)
            axis_index = axis[:, None, None].expand(-1, patches, 1)
            centered = (values - center).gather(-1, axis_index)
            value_range = centered.abs().masked_fill(~valid_mask[..., None], 0).amax(1, keepdim=True)
        for step in range(1, self.iters + 1):
            if global_read:
                weights = mass[:, None].expand(-1, self.num_slots, -1)
                updates = center.expand(-1, self.num_slots, -1)
            else:
                queries = self.split_heads(self.to_q(self.norm_slots(slots)))
                logits = torch.einsum("bhkd,bhnd->bhkn", queries, keys).mean(1) * self.scale
                weights = logits.masked_fill(~support, -torch.inf).softmax(-1)
                updates = weights @ values
            hidden = self.gru(updates.reshape(-1, width), slots.reshape(-1, width)).reshape_as(slots)
            hidden = hidden + self.mlp(self.norm_pre_ff(hidden))
            slots = self._write(hidden, updates, center, axis, value_range) if protect else hidden
            if on_read is not None:
                on_read(step, weights[:, None].expand(-1, self.heads, -1, -1))
            if on_step is not None:
                on_step(step, weights, updates, hidden, slots, groups, axis)
        return slots

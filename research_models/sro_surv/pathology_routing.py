"""Pathology-only reading variants on the recurrent SlotSPE backbone."""

import torch
import torch.nn.functional as F

from third_party.SlotSPE.models.slot_attention import MultiHeadSlotAttention


ROUTED_ARMS = frozenset(("A3", *(f"B{index}" for index in range(12))))

# The paired arms share every setting except the intervention they test.
ANCHOR_STRENGTH = 1.0
GENESIS_BANDWIDTH = 0.5
HOUBA_STRENGTH = 1.0
HOUBA_TEMPERATURE = 1.0
SINKHORN_ITERATIONS = 5
TRANSPORT_TEMPERATURE = 1.0
MESH_STEPS = 4
MESH_STEP_SIZE = 1.0
TRANSPORT_NOISE = 0.001


def _geometry(raw_features, valid):
    return F.normalize(
        raw_features.detach().float().masked_fill(~valid.unsqueeze(-1), 0), dim=-1
    )


def _anchor_affinity(directions, valid, count):
    """Select a central patch, then patches farthest from their nearest anchor."""
    available = valid.clone()
    center = F.normalize(directions.sum(dim=1), dim=-1)
    scores = torch.einsum("bnd,bd->bn", directions, center)
    nearest = torch.full_like(scores, -torch.inf)
    rows = []
    for _ in range(count):
        index = scores.masked_fill(~available, -torch.inf).argmax(dim=-1)
        active = available.gather(1, index[:, None])
        anchor = directions.gather(1, index[:, None, None].expand(-1, 1, directions.size(-1)))
        affinity = torch.einsum("bnd,bkd->bn", directions, anchor)
        rows.append(affinity.masked_fill(~active, 0))
        nearest = torch.maximum(nearest, affinity.masked_fill(~active, -torch.inf))
        available.scatter_(1, index[:, None], False)
        scores = -nearest
    return torch.stack(rows, dim=1)


def _genesis_masks(directions, valid, count, seed, *, permute):
    """Assign remaining soft coverage to one patch seed at a time."""
    masks = directions.new_zeros(valid.size(0), count, valid.size(1))
    for batch_index, patient_valid in enumerate(valid):
        indices = patient_valid.nonzero(as_tuple=True)[0]
        tokens = directions[batch_index, indices]
        length = tokens.size(0)
        priority_rng = torch.Generator(device=tokens.device).manual_seed(seed + 101)
        priority = torch.rand(length, device=tokens.device, generator=priority_rng)
        remaining = torch.ones_like(priority)
        available = torch.ones_like(priority, dtype=torch.bool)
        rows = []
        for _ in range(count - 1):
            index = (remaining * priority).masked_fill(~available, -1).argmax()
            index = index.view(1)
            seed_feature = tokens.index_select(0, index)
            distance = (tokens - seed_feature).square().sum(dim=-1)
            available_seed = available.gather(0, index)
            coverage = torch.exp(-distance / GENESIS_BANDWIDTH) * available_seed
            rows.append(remaining * coverage)
            remaining = remaining * (1 - coverage)
            available.scatter_(0, index, False)
        patient_masks = torch.stack([*rows, remaining])
        if permute:
            permutation_rng = torch.Generator(device=tokens.device).manual_seed(seed + 102)
            order = torch.randperm(length, device=tokens.device, generator=permutation_rng)
            patient_masks = patient_masks.index_select(1, order)
        masks[batch_index, :, indices] = patient_masks
    return masks


def _transport_perturbation(valid, heads, slots, seed):
    perturbation = torch.zeros(
        valid.size(0), heads, slots, valid.size(1), dtype=torch.float32, device=valid.device
    )
    for batch_index, patient_valid in enumerate(valid):
        indices = patient_valid.nonzero(as_tuple=True)[0]
        generator = torch.Generator(device=valid.device).manual_seed(seed + 301)
        noise = torch.randn(
            indices.numel(), heads, slots, device=valid.device, generator=generator
        )
        perturbation[batch_index, :, :, indices] = noise.permute(1, 2, 0)
    return perturbation * TRANSPORT_NOISE


def _sinkhorn(cost, valid, dual=None):
    """Log-domain balanced transport with uniform mass across valid patches."""
    active_columns = valid[:, None, None, :]
    log_row_mass = -torch.log(cost.new_tensor(cost.size(-2)))
    log_col_mass = -valid.sum(dim=-1).float().log()[:, None, None, None]
    kernel = -cost / TRANSPORT_TEMPERATURE
    columns = kernel.new_zeros(kernel.shape[:-2] + (1, kernel.size(-1)))
    if dual is not None:
        columns = dual
    columns = columns.masked_fill(~active_columns, -torch.inf)
    for _ in range(SINKHORN_ITERATIONS):
        rows = log_row_mass - torch.logsumexp(kernel + columns, dim=-1, keepdim=True)
        # Keep the kernel finite for the column normalizer so that padding
        # does not introduce derivatives of logsumexp over only -inf terms.
        columns = log_col_mass - torch.logsumexp(kernel + rows, dim=-2, keepdim=True)
        columns = columns.masked_fill(~active_columns, -torch.inf)
    return kernel + rows + columns, columns


def _transport_weights(logits, valid, perturbation, *, sharpen):
    cost = -logits.float() + perturbation
    current = cost.detach()
    dual = None
    if sharpen:
        # The entropy updates need gradients even during ordinary no_grad
        # validation. Differentiate the final transport to the original costs.
        with torch.enable_grad():
            for _ in range(MESH_STEPS):
                current = current.detach().requires_grad_(True)
                log_plan, dual = _sinkhorn(current, valid, dual)
                safe_log_plan = log_plan.masked_fill(~valid[:, None, None, :], 0)
                entropy = -(log_plan.exp() * safe_log_plan).sum()
                gradient, = torch.autograd.grad(entropy, current)
                norm = torch.linalg.vector_norm(gradient, dim=(-2, -1), keepdim=True)
                current = (current - MESH_STEP_SIZE * gradient / norm.clamp_min(1e-12)).detach()
                dual = dual.detach()
        cost = cost + (current - cost.detach())
    log_plan, _ = _sinkhorn(cost, valid, dual)
    with torch.no_grad():
        plan = log_plan.exp()
        rows = (plan.sum(dim=-1) - 1 / logits.size(-2)).abs().amax(dim=(-2, -1))
        col_mass = valid / valid.sum(dim=-1, keepdim=True)
        cols = (plan.sum(dim=-2) - col_mass[:, None, :]).abs().amax(dim=(-2, -1))
        marginal_residuals = torch.maximum(rows, cols)
    return log_plan.softmax(dim=-1).to(logits.dtype), marginal_residuals


class PathologyRoutingReader(MultiHeadSlotAttention):
    """Use native recurrent parameters with alternative pathology read weights.

    The optional callback receives one-based iteration indices and the actual
    normalized attention per head, in canonical slot order. Global and local
    readouts always use the same projected patch tokens.
    """

    def __init__(self, num_slots, dim, *, heads, iters, arm, seed=3):
        if arm not in ROUTED_ARMS:
            raise ValueError(f"unsupported pathology routing arm {arm!r}")
        if num_slots < 2:
            raise ValueError("pathology routing needs at least two slot positions")
        super().__init__(num_slots, dim, heads=heads, iters=iters)
        self.heads = heads
        self.arm = arm
        self.seed = seed
        self.slot_order_generator = torch.Generator().manual_seed(seed + 201)
        self.last_transport_residual = None

    def _update(self, updates, previous):
        updated = self.gru(
            updates.reshape(-1, self.dim), previous.reshape(-1, self.dim)
        ).reshape_as(previous)
        return updated + self.mlp(self.norm_pre_ff(updated))

    def _serial(self, slots, keys, values, valid, on_read):
        batch, count, width = slots.shape
        if self.training:
            priority = torch.rand(batch, count, generator=self.slot_order_generator)
            order = priority.argsort(dim=-1).to(slots.device)
        else:
            order = torch.arange(count, device=slots.device).expand(batch, -1)
        canonical = order.argsort(dim=-1)
        ordered = slots.gather(1, order.unsqueeze(-1).expand(-1, -1, width))
        evidence = valid.float()
        finals = []
        history = [[] for _ in range(self.iters)] if on_read is not None else None
        # Scaling a token before either linear projection leaves the linear's
        # bias unscaled. The key bias cancels in the patch softmax.
        key_bias = self.split_heads(self.to_k.bias.view(1, 1, -1))
        value_bias = self.split_heads(self.to_v.bias.view(1, 1, -1))
        key_signal = keys - key_bias
        value_signal = values - value_bias
        for initial in ordered.unbind(dim=1):
            slot = initial.unsqueeze(1)
            scale = evidence[:, None, None, :].to(keys.dtype)
            log_evidence = evidence.clamp_min(1e-8).log()[:, None, None, :]
            for index in range(self.iters):
                queries = self.split_heads(self.to_q(self.norm_slots(slot)))
                logits = torch.einsum("bhkd,bhnd->bhkn", queries, key_signal) * self.scale
                logits = logits * scale / HOUBA_TEMPERATURE
                logits = logits + HOUBA_STRENGTH * log_evidence.to(logits.dtype)
                weights = logits.masked_fill(~valid[:, None, None, :], -torch.inf).softmax(dim=-1)
                if history is not None:
                    history[index].append(weights)
                updates = torch.einsum("bhnd,bhkn->bhkd", value_signal, weights * scale)
                updates = self.combine_heads(self.merge_heads(updates + value_bias))
                slot = self._update(updates, slot)
            finals.append(slot)
            if self.arm == "B5":
                last_read = weights.float().mean(dim=1).squeeze(1)
                evidence = (evidence * (1 - last_read.square())).clamp_min(1e-8)
                evidence = evidence.masked_fill(~valid, 0)
        if history is not None:
            for index, entries in enumerate(history, 1):
                weights = torch.cat(entries, dim=2)
                restore_order = canonical[:, None, :, None].expand_as(weights)
                on_read(index, weights.gather(2, restore_order))
        return torch.cat(finals, dim=1).gather(
            1, canonical.unsqueeze(-1).expand(-1, -1, width)
        )

    def forward(self, inputs, valid_mask=None, *, on_read=None, noise=None,
                raw_features=None, prior=None, on_step=None, global_read=False):
        batch, patches, width = inputs.shape
        if valid_mask is None:
            valid_mask = torch.ones(batch, patches, dtype=torch.bool, device=inputs.device)
        if valid_mask.shape != inputs.shape[:2] or valid_mask.dtype != torch.bool:
            raise ValueError("valid mask must be boolean with shape [batch, patches]")
        if not valid_mask.any(dim=-1).all():
            raise ValueError("each patient must have a valid patch")
        if noise is None:
            noise = torch.randn(
                batch, self.num_slots, width, device=inputs.device, dtype=inputs.dtype
            )
        if global_read:
            return uniform_recurrent_read(self, inputs, valid_mask, noise, on_read, on_step)
        inputs = inputs.masked_fill(~valid_mask.unsqueeze(-1), 0)
        count = self.num_slots if self.arm == "A3" else self.num_slots - 1
        patch_mass = valid_mask.to(inputs.dtype) / valid_mask.sum(dim=-1, keepdim=True)
        global_slot = torch.einsum("bn,bnd->bd", patch_mass, inputs).unsqueeze(1)
        self.last_transport_residual = None
        if self.arm == "B0":
            if on_step is not None:
                raise ValueError("B0 has no recurrent updates to trace")
            if on_read is not None:
                weights = patch_mass[:, None, None, :].expand(-1, self.heads, count, -1)
                for index in range(1, self.iters + 1):
                    on_read(index, weights)
            return global_slot.expand(-1, self.num_slots, -1)

        slots = self.slots_mu + self.slots_logsigma.exp() * noise[:, :count]
        normalized = self.norm_input(inputs)
        keys = self.split_heads(self.to_k(normalized))
        values = self.split_heads(self.to_v(normalized))
        if self.arm in {"B4", "B5"}:
            if on_step is not None:
                raise ValueError("round state tracing is available for the parallel reader")
            local = self._serial(slots, keys, values, valid_mask, on_read)
            return torch.cat((global_slot, local), dim=1)

        anchor_bias = None
        if self.arm in {"A3", "B2", "B3"}:
            if raw_features is None or raw_features.shape[:2] != inputs.shape[:2]:
                raise ValueError(f"{self.arm} requires aligned raw UNI features")
            directions = _geometry(raw_features, valid_mask)
            if self.arm == "A3":
                anchor_bias = ANCHOR_STRENGTH * _anchor_affinity(directions, valid_mask, count)
            else:
                prior = _genesis_masks(
                    directions, valid_mask, count, self.seed, permute=self.arm == "B2"
                )
        elif self.arm in {"B8", "B9", "B10", "B11"}:
            if prior is None or prior.shape != (batch, count, patches):
                raise ValueError(f"{self.arm} requires a [batch, local_slots, patches] prior")
        if prior is not None:
            prior = prior.float().masked_fill(~valid_mask.unsqueeze(1), 0)
        active = prior.sum(dim=-1, keepdim=True) > 0 if prior is not None else None
        if on_step is not None:
            groups = torch.arange(count, device=inputs.device).expand(batch, -1)
            if active is not None:
                groups = groups.masked_fill(~active.squeeze(-1), -1)
        perturbation = None
        residuals = []
        if self.arm in {"B6", "B7"}:
            perturbation = _transport_perturbation(valid_mask, self.heads, count, self.seed)
        for index in range(1, self.iters + 1):
            queries = self.split_heads(self.to_q(self.norm_slots(slots)))
            logits = torch.einsum("bhkd,bhnd->bhkn", queries, keys) * self.scale
            if anchor_bias is not None:
                logits = logits + anchor_bias.unsqueeze(1).to(logits.dtype)
            if perturbation is not None:
                weights, marginal_error = _transport_weights(
                    logits, valid_mask, perturbation, sharpen=self.arm == "B7"
                )
                residuals.append(marginal_error)
            else:
                weights = (logits.softmax(dim=-2) + self.eps).masked_fill(
                    ~valid_mask[:, None, None, :], 0
                )
                if prior is not None:
                    weights = weights.float() * prior.unsqueeze(1)
                weights = F.normalize(weights, p=1, dim=-1).to(values.dtype)
            if on_read is not None:
                on_read(index, weights)
            update = torch.einsum("bhnd,bhkn->bhkd", values, weights)
            update = self.combine_heads(self.merge_heads(update))
            updated = self._update(update, slots)
            if active is not None:
                # An uncovered local slot has no data-dependent update. Give
                # downstream layers the same global control at that position.
                updated = torch.where(active, updated, global_slot)
            slots = updated
            if on_step is not None:
                on_step(index, weights, update, slots, groups)
        if residuals:
            self.last_transport_residual = torch.stack(residuals, dim=1)
        if self.arm == "A3":
            return slots
        return torch.cat((global_slot, slots), dim=1)


def uniform_recurrent_read(reader, inputs, valid, noise, on_read, on_step):
    """Use one uniform read in the reader value space and broadcast its states."""
    if valid is None:
        valid = torch.ones(inputs.shape[:2], dtype=torch.bool, device=inputs.device)
    normalized = reader.norm_input(inputs.masked_fill(~valid[..., None], 0))
    values = reader.split_heads(reader.to_v(normalized))
    mass = valid.to(values.dtype) / valid.sum(-1, keepdim=True)
    per_head = torch.einsum("bn,bhnd->bhd", mass, values).unsqueeze(2)
    update = reader.combine_heads(reader.merge_heads(per_head))
    slots = reader.slots_mu + reader.slots_logsigma.exp() * noise[:, :1]
    weights = mass[:, None, None].expand(-1, values.size(1), reader.num_slots, -1)
    groups = torch.zeros(weights.shape[0], reader.num_slots, dtype=torch.long, device=weights.device)
    for step in range(1, reader.iters + 1):
        hidden = reader.gru(update[:, 0], slots[:, 0]).unsqueeze(1)
        slots = hidden + reader.mlp(reader.norm_pre_ff(hidden))
        if on_read is not None:
            on_read(step, weights)
        if on_step is not None:
            on_step(step, weights, update.expand(-1, reader.num_slots, -1),
                    slots.expand(-1, reader.num_slots, -1), groups)
    return slots.expand(-1, reader.num_slots, -1)

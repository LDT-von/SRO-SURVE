"""Shared helpers for replaying checkpoints and measuring slot reading behaviour."""

import torch


def overlap_pairs(distribution):
    """BC for each slot pair, per patient. distribution: [P, K, N]."""
    root = distribution.double().clamp_min(0).sqrt()
    gram = torch.einsum("psn,ptn->pst", root, root).clamp(0.0, 1.0)
    count = distribution.shape[1]
    off = ~torch.eye(count, dtype=torch.bool)
    return gram[:, off].reshape(distribution.shape[0], -1)


def summarize_reading(distribution, threshold=0.99):
    pairs = overlap_pairs(distribution)
    count = distribution.shape[1]
    root = distribution.double().clamp_min(0).sqrt()
    gram = torch.einsum("psn,ptn->pst", root, root).clamp(0.0, 1.0)
    matrix = gram.mean(dim=0)
    # A slot is "co-reading" when it saturates against at least one partner.
    saturated = (matrix >= threshold).float().sum(dim=1)
    return {
        "mean_pair_BC": float(pairs.mean()),
        "median_pair_BC": float(pairs.median()),
        "max_pair_BC": float(pairs.max()),
        "saturated_pair_fraction": float((pairs >= threshold).double().mean()),
        "patients_with_saturated_pair_fraction": float(
            (pairs >= threshold).any(dim=1).double().mean()
        ),
        "pair_count_per_patient": int(pairs.shape[1]),
        "patients": int(distribution.shape[0]),
        "mean_BC_matrix": matrix.tolist(),
        "slots_saturated_against_any": int((saturated > 0).sum()),
        "slots_saturated_against_all": int((saturated == count - 1).sum()),
        "slots_isolated": int((saturated == 0).sum()),
    }


def slot_geometry(slots):
    """slots: [P, K, W] -> pairwise cosine and across-patient spread."""
    x = slots.detach().double()
    patients, count, _ = x.shape
    norms = x.norm(dim=-1)
    unit = x / norms.clamp_min(1e-12).unsqueeze(-1)
    gram = torch.einsum("pid,pjd->pij", unit, unit).clamp(-1.0, 1.0)
    off = ~torch.eye(count, dtype=torch.bool)
    pairs = gram[:, off].reshape(patients, -1)
    spread = x.std(dim=0, unbiased=False).square().mean().sqrt()
    return {
        "mean_pair_cosine": float(pairs.mean()),
        "median_pair_cosine": float(pairs.median()),
        "max_pair_cosine": float(pairs.max()),
        "across_patient_std_rms": float(spread),
        "mean_norm": float(norms.mean()),
        "zero_slot_fraction": float((norms == 0).double().mean()),
    }


class ReaderTap:
    """Record a slot reader's per-round reading weights and its final slots.

    The reader's own forward is reused unchanged, so the recorded readings and
    slots are exactly the ones the model used. The omics reader is invoked
    several times inside one forward (for reconstruction and for the measured
    pathways); only the last invocation of each batch is committed, which is
    the measured-RNA read that the reported scores depend on.
    """

    def __init__(self, reader):
        self.reader = reader
        self.original = reader.forward
        self.last_reads = {}
        self.last_slots = None
        self.reads = {}
        self.slots = []
        reader.forward = self._forward

    def _forward(self, inputs, valid_mask=None, *, on_read=None, noise=None):
        captured = {}

        def tap(step, weights):
            # weights: [B, H, K, N]; average the heads to get [B, K, N].
            captured.setdefault(step, []).append(weights.mean(dim=1).detach().cpu())
            if on_read is not None:
                on_read(step, weights)

        slots = self.original(inputs, valid_mask, on_read=tap, noise=noise)
        self.last_reads = {
            step: torch.cat(values, dim=0) for step, values in captured.items()
        }
        self.last_slots = slots.detach().cpu()
        return slots

    def restore(self):
        self.reader.forward = self.original

    def reset(self):
        """Clear the pending per-batch capture before a new forward."""
        self.last_reads = {}
        self.last_slots = None

    def commit(self):
        """Fold the last capture of this batch into the accumulated totals."""
        for step, distribution in self.last_reads.items():
            if step in self.reads:
                self.reads[step] = torch.cat([self.reads[step], distribution], dim=0)
            else:
                self.reads[step] = distribution
        if self.last_slots is not None:
            self.slots.append(self.last_slots)

    def slot_tensor(self):
        return torch.cat(self.slots, dim=0)

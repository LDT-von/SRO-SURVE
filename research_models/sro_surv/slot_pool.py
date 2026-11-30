"""Pool slot contributions into discrete-time survival logits."""

from numbers import Integral, Real

from torch import Tensor, nn


class SlotRiskPooling(nn.Module):
    """Compute a weighted sum of per-slot logits for each survival interval."""

    def __init__(
        self,
        width: int,
        bins: int,
        slots: int,
        *,
        mode: str = "temporal",
        uniform_mass: float = 0.2,
    ):
        super().__init__()
        for name, size in (("width", width), ("bins", bins), ("slots", slots)):
            if isinstance(size, bool) or not isinstance(size, Integral) or size < 1:
                raise ValueError(f"{name} must be a positive integer")
        if mode not in ("mean", "softmax", "temporal"):
            raise ValueError(f"unknown slot pooling mode: {mode!r}")
        if (
            isinstance(uniform_mass, bool)
            or not isinstance(uniform_mass, Real)
            or not 0 <= uniform_mass <= 1
        ):
            raise ValueError("uniform_mass must be a number in [0, 1]")

        self.width = width
        self.bins = bins
        self.slots = slots
        self.mode = mode
        self.uniform_mass = float(uniform_mass)
        self.slot_logits = nn.Linear(width, bins)
        self.score = None if mode == "mean" else nn.Linear(
            width, bins if mode == "temporal" else 1, bias=False
        )

    def forward(self, slots: Tensor) -> tuple[Tensor, Tensor]:
        """Return pooled logits `[B,T]` and slot weights `[B,K,T]`."""
        if slots.ndim != 3 or slots.shape[1:] != (self.slots, self.width):
            raise ValueError(
                f"expected slot tensor [B, {self.slots}, {self.width}], "
                f"got {tuple(slots.shape)}"
            )

        logits = self.slot_logits(slots)
        if self.score is None:
            weights = logits.new_full(logits.shape, 1.0 / self.slots)
        else:
            weights = self.score(slots).softmax(dim=1)
            if self.mode == "temporal":
                weights = (
                    self.uniform_mass / self.slots
                    + (1.0 - self.uniform_mass) * weights
                )
            else:
                weights = weights.expand_as(logits)
        return (weights * logits).sum(dim=1), weights

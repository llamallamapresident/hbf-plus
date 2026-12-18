"""Flash-tier admission rules and the drive-writes-per-day write budget.

Flow stage: flash tier; the offload tier asks before each write (docs/hbf-plus.md).
"""

from __future__ import annotations

from collections import OrderedDict
from typing import Hashable

Key = Hashable


class AdmissionRule:
    """Decides whether a block offered to the flash tier is written."""

    def admit(self, key: Key) -> bool:
        raise NotImplementedError


class AlwaysAdmit(AdmissionRule):
    """Write every offered block (TokenSim's Mooncake default)."""

    def admit(self, key):
        return True


class SecondHitAdmit(AdmissionRule):
    """Write a block on its ``threshold``-th offer, kept in a bounded LRU history.

    SGLang HiCache ``write_through_selective`` with threshold 2 (sglang@aa1fb70).
    """

    def __init__(
        self, capacity_blocks: int, threshold: int = 2, history_factor: float = 4.0
    ):
        self.threshold = max(1, int(threshold))
        self.history_limit = max(1, int(capacity_blocks * history_factor))
        self.history: OrderedDict[Key, int] = OrderedDict()  # key -> offers so far

    # second-hit admission: write a block only on its 2nd offer (threshold)
    def admit(self, key):
        count = self.history.pop(key, 0) + 1  # remove the old LRU position
        # qualify the block for admission after enough offers
        if count >= self.threshold:
            return True
        # remember recent offers within a bounded history of block keys
        self.history[key] = count
        while len(self.history) > self.history_limit:
            self.history.popitem(last=False)
        return False


ADMISSION_RULES = {"always": AlwaysAdmit, "second_hit": SecondHitAdmit}


def make_admission_rule(name: str, capacity_blocks: int, **options) -> AdmissionRule:
    """Build the rule ``name`` for a tier of ``capacity_blocks`` blocks."""
    if name == "always":
        return AlwaysAdmit()
    if name == "second_hit":
        return SecondHitAdmit(capacity_blocks, **options)
    raise ValueError(
        f"unknown offload admission policy {name!r}; expected one of {sorted(ADMISSION_RULES)}"
    )


class WriteBudget:
    """Token bucket over written blocks that holds a device to its DWPD rating.

    Refills ``dwpd * capacity_bytes / 86,400`` bytes/s and holds ``burst_s`` of it.
    """

    def __init__(
        self, dwpd: float, capacity_bytes: int, block_bytes: int, burst_s: float = 60.0
    ):
        if dwpd <= 0:
            raise ValueError("write budget DWPD must be positive")
        self.rate = dwpd * capacity_bytes / 86_400.0 / max(1, block_bytes)  # blocks/s
        self.size = max(1.0, self.rate * burst_s)
        self.tokens = self.size  # starts full
        self.last = 0.0
        self.denied = 0
        self.granted = 0

    def take(self, now: float) -> bool:
        """Spend one block's token at ``now``; False refuses the write."""
        if now > self.last:
            self.tokens = min(self.size, self.tokens + (now - self.last) * self.rate)
            self.last = now
        if self.tokens >= 1.0:
            self.tokens -= 1.0
            self.granted += 1
            return True
        self.denied += 1
        return False

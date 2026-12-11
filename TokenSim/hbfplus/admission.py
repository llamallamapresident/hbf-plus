"""Swappable admission rules for the flash (offload) tier, plus a write budget.

An admission rule decides whether a block offered to the offload tier is
written. TokenSim's Mooncake store writes every offered block (``always``);
the HBF Sucks? paper measures that this sends flash a write-heavy stream.

* ``always``: TokenSim's Mooncake default (write every offered block).
* ``second_hit``: write a block on its second offer. This is SGLang HiCache's
  ``write_through_selective`` rule, which backs a node up only after
  ``write_through_threshold = 2`` hits
  (https://github.com/sgl-project/sglang/blob/aa1fb7030b8b10a2cde0587964442b9465905f2d/python/sglang/srt/mem_cache/unified_cache/storage_attachment.py,
  ``1 if write_through else 2``). Offers are remembered in a bounded LRU
  history (a ghost list) of ``history_factor`` times the tier's capacity
  (vLLM's ARC caps its ghosts at 1x; SGLang counts hits only on resident nodes).

The write budget is a token bucket over written blocks, the standard way to
hold a flash device to a drive-writes-per-day (DWPD) rating: refill at
``DWPD * capacity / 86,400`` bytes per second and hold ``burst_s`` seconds of
refill. A write without a token is refused (the block is simply not cached).
The offload tier passes the capacity the rating is stated on: the device's
``dwpd_capacity_bytes`` when its preset records one, else the modeled capacity
(TokenSim/mooncake/ssd.py).
"""

from __future__ import annotations

from collections import OrderedDict
from typing import Hashable

Key = Hashable


class AdmissionRule:
    name = "base"

    def admit(self, key: Key) -> bool:
        raise NotImplementedError


class AlwaysAdmit(AdmissionRule):
    name = "always"

    def admit(self, key):
        return True


class SecondHitAdmit(AdmissionRule):
    """Admit a key once it has been offered ``threshold`` times."""

    name = "second_hit"

    def __init__(
        self, capacity_blocks: int, threshold: int = 2, history_factor: float = 4.0
    ):
        self.threshold = max(1, int(threshold))
        self.history_limit = max(1, int(capacity_blocks * history_factor))
        self.history: OrderedDict[Key, int] = OrderedDict()

    def admit(self, key):
        count = self.history.pop(key, 0) + 1
        if count >= self.threshold:
            return True
        self.history[key] = count
        while len(self.history) > self.history_limit:
            self.history.popitem(last=False)
        return False


ADMISSION_RULES = {"always": AlwaysAdmit, "second_hit": SecondHitAdmit}


def make_admission_rule(name: str, capacity_blocks: int, **options) -> AdmissionRule:
    if name == "always":
        return AlwaysAdmit()
    if name == "second_hit":
        return SecondHitAdmit(capacity_blocks, **options)
    raise ValueError(
        f"unknown offload admission policy {name!r}; expected one of {sorted(ADMISSION_RULES)}"
    )


class WriteBudget:
    """Token bucket over written blocks, refilled from a DWPD rating.

    ``rate_blocks_per_s = dwpd * capacity_bytes / 86,400 / block_bytes``; the
    bucket holds ``max(1, rate * burst_s)`` tokens and starts full.
    """

    def __init__(
        self, dwpd: float, capacity_bytes: int, block_bytes: int, burst_s: float = 60.0
    ):
        if dwpd <= 0:
            raise ValueError("write budget DWPD must be positive")
        self.dwpd = float(dwpd)
        self.rate = dwpd * capacity_bytes / 86_400.0 / max(1, block_bytes)
        self.size = max(1.0, self.rate * burst_s)
        self.tokens = self.size
        self.last = 0.0
        self.denied = 0
        self.granted = 0

    def take(self, now: float) -> bool:
        if now > self.last:
            self.tokens = min(self.size, self.tokens + (now - self.last) * self.rate)
            self.last = now
        if self.tokens >= 1.0:
            self.tokens -= 1.0
            self.granted += 1
            return True
        self.denied += 1
        return False

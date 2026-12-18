"""Weights in HBF that share the KV tier's stacks: its capacity and its read lane.

Flow stage: KV store (capacity reserve) and step latency (reads queue with KV I/O).
Detail: docs/hbf-plus.md, Weights in HBF (``share_stacks``).
"""

from __future__ import annotations

import copy
from dataclasses import replace

from TokenSim.errors import ConfigurationError
from TokenSim.storage import BackendSpec


def store_config_with_weights(extra_config: dict | None, offloaded) -> dict:
    """The store's options with the worker's HBF-resident weights reserved on its tier.

    Rank 0 stands for its tensor-parallel group, so the reserve is one worker's weights.
    """
    config = copy.deepcopy(dict(extra_config or {}))
    if offloaded is None or not offloaded.share_stacks:
        return config
    offload = config.get("offload")
    if offload is None:
        raise ConfigurationError(
            "hbf_weights share_stacks needs the store's offload tier on the HBF stacks"
        )
    reserved = int(offloaded.total_bytes)
    if reserved > 0:
        if isinstance(offload, BackendSpec):
            config["offload"] = replace(offload, reserved_bytes=reserved)
        else:
            offload["reserved_bytes"] = reserved
    return config


class KVTierReadLane:
    """Charges a worker's HBF weight reads to its KV tier's read lane."""

    def __init__(self, env, connector):
        self.env = env
        self.connector = connector
        if self._tier() is None:
            raise ConfigurationError(
                "hbf_weights share_stacks needs a Mooncake store with an offload tier"
            )

    def _tier(self):
        """The connector's offload tier, or None without a store service."""
        service = getattr(self.connector, "service", None)
        return service.store.offload if service is not None else None

    # expose weight reads to contention with kv
    def charge(self, seconds: float, fixed_seconds: float = 0.0) -> float:
        """Book ``seconds`` of weight reads from now; return the wait for the lane.

        ``fixed_seconds`` is the first-byte latency, overlapped as for KV reads.
        """
        tier = self._tier()
        # skip lane booking when there is no device work to charge
        if seconds <= 0.0 or tier is None:
            return 0.0
        fixed = min(fixed_seconds, seconds)  # keep the remaining byte time nonnegative
        # OffloadTier._queued is the KV lane model; a tier that books planes
        # takes the weights as one read striped over every plane.
        _, wait = tier._queued(
            "read",
            (fixed, seconds - fixed),
            self.env.now,
            self.connector.config.kv_rank,
            planes="all",
        )
        return wait  # queue delay alone is extra step time

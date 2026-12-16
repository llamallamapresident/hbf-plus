"""Weights in HBF that share the KV tier's stacks: its capacity and its read lane.

Flow stage: KV store (capacity reserve) and step latency (reads queue with KV I/O).
Detail: docs/hbf-plus.md, Weights in HBF (``share_stacks``).
"""

from __future__ import annotations

import copy
import inspect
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
        self._striped = None  # (tier, whether its lane model books planes)
        if self._tier() is None:
            raise ConfigurationError(
                "hbf_weights share_stacks needs a Mooncake store with an offload tier"
            )

    def _tier(self):
        """The connector's offload tier, or None without a store service."""
        service = getattr(self.connector, "service", None)
        return service.store.offload if service is not None else None

    def charge(self, seconds: float, fixed_seconds: float = 0.0) -> float:
        """Book ``seconds`` of weight reads from now; return the wait for the lane.

        ``fixed_seconds`` is the first-byte latency, overlapped as for KV reads.
        """
        tier = self._tier()
        if seconds <= 0.0 or tier is None:
            return 0.0
        fixed = min(fixed_seconds, seconds)
        # OffloadTier._queued is the lane model KV reads and writes use. A
        # tier that books programs per plane takes the weights as one read
        # striped over every plane.
        if self._striped is None or self._striped[0] is not tier:
            self._striped = (tier, self._takes_planes(tier))
        striped = {"planes": "all"} if self._striped[1] else {}
        _, wait = tier._queued(
            "read",
            (fixed, seconds - fixed),
            self.env.now,
            self.connector.config.kv_rank,
            **striped,
        )
        return wait

    @staticmethod
    def _takes_planes(tier) -> bool:
        """Whether the tier's lane model accepts a ``planes`` argument."""
        return "planes" in inspect.signature(tier._queued).parameters

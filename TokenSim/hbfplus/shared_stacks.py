"""Model weights and the KV tier in the same HBF stacks (hbf-plus).

With ``hbf_weights`` option ``share_stacks``, the weights a worker moves to
HBF live in the stacks that also hold its KV tier, which has two effects.

1. Capacity. The store reserves the worker's HBF-resident weight bytes on the
   tier's device (``offload.reserved_bytes``), so the KV tier holds that much
   less. TokenSim simulates a tensor-parallel group through rank 0, whose
   tier is its own GPU's stacks, so the reservation is one worker's weights.
2. Read bandwidth. A step's weight reads occupy the tier's read lane from
   the start of the step's compute for as long as the stacks take to stream
   them (``KVTierReadLane``). A KV read issued while they stream waits for
   them, and the weight reads wait for KV I/O already in the lane, which then
   lengthens the step. The lane follows the tier's ``media_queue`` and
   ``media_rw`` options, so under ``read_priority`` a weight read also waits
   out the page program in service, and a tier that books programs per plane
   reads the weights from every plane. TokenSim blocks a step on its KV loads
   before the step computes, so the two streams meet only when one is still
   in flight as the other starts.
"""

from __future__ import annotations

import copy
import inspect
from dataclasses import replace

from TokenSim.errors import ConfigurationError
from TokenSim.storage import BackendSpec


def store_config_with_weights(extra_config: dict | None, offloaded) -> dict:
    """The store's options, with HBF-resident weights reserved on its tier."""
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
        service = getattr(self.connector, "service", None)
        return service.store.offload if service is not None else None

    def charge(self, seconds: float, fixed_seconds: float = 0.0) -> float:
        """Book ``seconds`` of weight reads from now; return the wait for the lane.

        ``fixed_seconds`` is the read's first-byte latency, which the lane
        overlaps with other outstanding I/O as it does for KV reads.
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
        return "planes" in inspect.signature(tier._queued).parameters

"""Uniform block-store transfer plans, cache namespaces and serialized keys."""

from __future__ import annotations

from typing import Any
from functools import cached_property
import json
from TokenSim.llm.llm_request import Request
from TokenSim.mooncake import PoolKey, Segment, pool_keys_for_request
from ..metadata import ConnectorTransferPlan


class BlockTransferPlans:
    """Uniform block-store transfer plans, cache namespaces and serialized keys."""

    # build a tier read plan for this worker
    def _build_load_plan(
        self,
        req: Request,
        load_info: dict[str, Any],
    ) -> ConnectorTransferPlan:
        # size the matched blocks and select the source tier
        blocks = int(load_info["blocks"])
        bytes_ = blocks * self.block_bytes
        tier = load_info.get("tier") or "memory"
        # describe the transfer from the store tier to gpu memory
        transfer = self.transfer_engine.create_transfer(
            source_segment=Segment(
                name=f"store-{tier}", tier="dram" if tier == "memory" else tier
            ),
            target_segment=Segment(name=f"worker-{self.config.kv_rank}", tier="vram"),
            blocks=blocks,
            bytes_=bytes_,
            protocol=self.options.protocol,
            kind="store",
            topology="cross_node",
        )
        # retain the matched pool keys and serialize them for metadata
        pool_keys = list(load_info["keys"][:blocks])
        self._request_keys[req.id] = pool_keys
        keys = [key.to_string() for key in pool_keys]
        # store path latency and overlapping local link byte time separately
        return ConnectorTransferPlan(
            request_ids=[req.id],
            request_block_counts={req.id: blocks},
            target_worker_id=self.config.kv_rank,
            blocks=blocks,
            bytes=bytes_,
            latency=self._transfer_latency(transfer, offload=tier != "memory"),
            kind="load",
            keys=keys,
            tier=tier,
            async_transfer=self.options.load_async,
            extra={
                "protocol": transfer.protocol,
                "connector": self.name,
                "pool_keys": pool_keys,
                "link_s": self._link_seconds(transfer, offload=tier != "memory"),
            },
        )

    # build a store write plan for computed blocks
    def _build_save_plan(
        self, req: Request, keys: list[PoolKey]
    ) -> ConnectorTransferPlan | None:
        # select the full prompt blocks computed through this step
        computed = min(req.prefill_len, req.num_computed_tokens + req.step_tokens)
        full_blocks = min(len(keys), computed // self.block_size)
        if full_blocks == 0:
            return None
        pool_keys = keys[:full_blocks]
        key_strings = self._key_strings_for_request(req)[:full_blocks]
        if self._aligned:
            # mirror the worker's batch_is_exist before put
            # transfer and write only keys missing from the store
            missing = self.service.store.missing_indices(pool_keys)
            if not missing:
                self._request_keys[req.id] = pool_keys
                return None
            pool_keys = [pool_keys[i] for i in missing]
            key_strings = [key_strings[i] for i in missing]
        # register the selected keys and size the gpu-to-store transfer
        self._request_keys[req.id] = pool_keys
        blocks = len(pool_keys)
        bytes_ = blocks * self.block_bytes
        transfer = self.transfer_engine.create_transfer(
            source_segment=Segment(name=f"worker-{self.config.kv_rank}", tier="vram"),
            target_segment=Segment(name="store-memory", tier="dram"),
            blocks=blocks,
            bytes_=bytes_,
            kind="store",
            topology="cross_node",
        )
        # record path latency and separate local link byte time in the plan
        return ConnectorTransferPlan(
            request_ids=[req.id],
            request_block_counts={req.id: blocks},
            source_worker_id=self.config.kv_rank,
            blocks=blocks,
            bytes=bytes_,
            # time the offload path for writes to an enabled offload tier
            # the host tier is a pass-through when it has no dram capacity
            latency=self._transfer_latency(
                transfer, offload=self.options.enable_offload
            ),
            kind="save",
            keys=key_strings,
            tier="memory",
            async_transfer=self.options.load_async,
            extra={
                "protocol": transfer.protocol,
                "connector": self.name,
                "pool_keys": pool_keys,
                "request": req,
                "link_s": self._link_seconds(
                    transfer, offload=self.options.enable_offload
                ),
            },
        )

    # return the request's pool keys
    def _keys_for_request(self, req: Request) -> list[PoolKey]:
        return self._request_key_bundle(req)[0]

    # return the request's serialized pool keys
    def _key_strings_for_request(self, req: Request) -> list[str]:
        return self._request_key_bundle(req)[1]

    # encode cache layout and model identity
    @cached_property
    def store_namespace(self):
        cache = self.cache_config
        model = getattr(cache, "model_spec", None)
        parallel = getattr(cache, "parallel_config", None)
        shape = [
            self.block_size,
            self.block_bytes,
            getattr(parallel, "tensor_parallel_size", 1),
            getattr(parallel, "pipeline_parallel_size", 1),
            getattr(model, "kv_cache_dtype", None),
            getattr(model, "dtype", None),
            model.cache_signature() if model is not None else None,
        ]
        return "@layout:" + json.dumps(shape, separators=(",", ":"))

    # cache structured and serialized request keys
    def _request_key_bundle(self, req: Request) -> tuple[list[PoolKey], list[str]]:
        bundle = self._keys_cache.get(req.id)
        if bundle is None:
            # namespace prefix keys by model layout, tenant, group, and rank
            keys = pool_keys_for_request(
                req,
                model_name=self.model_name,
                rank_info=self.rank_info,
                store_namespace=self.store_namespace,
                cache_prefix=self.options.cache_prefix,
                tenant_id=self.options.tenant_id,
                group_id=int(self.options.group_id),
                pcp_rank=int(self.options.pcp_rank),
                dcp_rank=int(self.options.dcp_rank),
            )
            bundle = (keys, [key.to_string() for key in keys])
            self._keys_cache[req.id] = bundle
        return bundle

    # resolve a plan's structured pool keys
    def _pool_keys_from_plan(self, plan: ConnectorTransferPlan) -> list[PoolKey]:
        pool_keys = plan.extra.get("pool_keys")
        if pool_keys is not None:
            return list(pool_keys)
        # resolve externally built plans against live request keys
        key_lookup = {
            key.to_string(): key for keys in self._request_keys.values() for key in keys
        }
        result = []
        for key_string in plan.keys:
            key = key_lookup.get(key_string)
            if key is not None:
                result.append(key)
        return result

    # select plans by connector or supported tier
    def _own_plans(
        self, plans: list[ConnectorTransferPlan]
    ) -> list[ConnectorTransferPlan]:
        offload = self.service.store.offload
        return [
            plan
            for plan in plans
            if plan.extra.get("connector") == self.name
            or plan.tier == "memory"
            or (offload is not None and plan.tier == offload.tier)
        ]

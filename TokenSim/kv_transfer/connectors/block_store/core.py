"""Uniform Mooncake block-store runtime and connector lifecycle."""

from __future__ import annotations

from typing import Any
from TokenSim.config.config import CacheConfig, KVTransferConfig
from TokenSim.llm.llm_request import Request
from TokenSim.mooncake import PoolKey
from TokenSim.mooncake.service import get_mooncake_service
from TokenSim.mooncake.config import parse_mooncake_config
from TokenSim.mooncake.metrics import MooncakeStats
from TokenSim.mooncake.transfer_engine import TransferEngineSimulator
from TokenSim.errors import ConfigurationError
from TokenSim.hbfplus.shared_stacks import store_config_with_weights
from TokenSim.hbfplus.write_buffer import AsyncWriteBuffer
from ..base import BaseKVConnector
from ..metadata import (
    ConnectorTransferPlan,
    KVConnectorMetadata,
    KVConnectorWorkerMetadata,
)
from .plans import BlockTransferPlans
from .paths import TransferPaths
from .saves import SavePath


class BlockStore(TransferPaths, BlockTransferPlans, SavePath, BaseKVConnector):
    """Uniform Mooncake block-store runtime and connector lifecycle."""

    name = "MooncakeStoreConnector"

    # initialize block layout, store service, and policies
    def __init__(
        self,
        config: KVTransferConfig,
        cache_config: CacheConfig | None = None,
    ) -> None:
        super().__init__(config, cache_config)
        self.block_bytes = 1
        self.block_size = 1
        self.model_name = "unknown"
        self.rank_info = None
        # derive block geometry and key identity from the cache config
        if cache_config is not None:
            self.block_size = int(cache_config.block_size)
            self.block_bytes = int(
                cache_config.block_size * cache_config.size_per_token
            )
            self.model_name = cache_config.model
            self.rank_info = getattr(cache_config, "rank_info", None)
        # hbf-plus: reserve stack space for weights (TokenSim/hbfplus/shared_stacks.py)
        self._store_config = store_config_with_weights(
            config.kv_connector_extra_config,
            getattr(cache_config, "hbf_offloaded_weights", None),
        )
        self.options = parse_mooncake_config(self._store_config)
        self.transfer_engine = TransferEngineSimulator(self.options)
        # require a single replica and wait for i/o completion
        if self.options.replica_num != 1:
            raise ConfigurationError(
                "uniform Mooncake storage supports a single replica"
            )
        if self.options.transfer_overlap:
            raise ConfigurationError(
                "uniform metadata timing does not support transfer_overlap; it waits for I/O completion"
            )
        self.host_link = self.network_link = None
        parallel = getattr(cache_config, "parallel_config", None)
        world_size = parallel.world_size if parallel is not None else 1
        self._bind_service(world_size)
        # mooncake mirrors vLLM MooncakeStoreConnector in kv_connector/v1/mooncake/store/
        # reference under ref/vllm, every_step keeps historical TokenSim saves
        self._aligned = self.options.save_policy == "mooncake"
        self._pending_loads: dict[int, dict[str, Any]] = {}
        self._request_keys: dict[int, list[PoolKey]] = {}
        # compute each request's key chain and string form once per admission
        self._keys_cache: dict[int, tuple[list[PoolKey], list[str]]] = {}
        self._saved_request_ids: set[int] = set()
        self._pending_async_loads: set[int] = set()
        self._pending_async_puts: set[int] = set()
        self._delayed_releases: dict[int, tuple[Request, list[int]]] = {}
        self._block_releaser: Any | None = None
        # hbf-plus: write_through saves at prefill end (TokenSim)
        # write_back saves on gpu eviction (SGLang HiCache, arXiv 2609.39131)
        self._write_back = self.options.write_policy == "write_back"
        self._gpu_to_pool: dict[Any, PoolKey] = {}
        self._gpu_hits: dict[Any, int] = {}
        self._pending_demotions: list[PoolKey] = []
        # hbf-plus: hold async write data until completion when save_async is enabled
        self._write_buffer = (
            AsyncWriteBuffer(self.options.async_write_buffer_bytes)
            if self.options.save_async
            else None
        )
        self._held_until: dict[str, float] = (
            {}
        )  # release time for each block held by an async write

    # bind the store and register connector stats
    def _bind_service(self, world_size, owner=None, contributor=None):
        self.service = get_mooncake_service(
            self.config,
            block_bytes=self.block_bytes,
            extra_config=self._store_config,
            owner=owner,
            contributor=contributor,
            ranks=world_size,
        )
        self.mooncake_stats = MooncakeStats()
        self.service.store.register_storage_stats(self.mooncake_stats)

    # hbf-plus: register the write_back eviction callback
    def attach_kv_cache_manager(self, manager) -> None:
        """hbf-plus: under write_back, hear about GPU prefix-cache evictions."""
        self._kv_manager = manager
        if self._write_back:
            manager.on_evict = self._on_gpu_evict

    # write-back: write a block to flash when HBM evicts it
    def _on_gpu_evict(self, gpu_key) -> None:
        """Queue an evicted prompt block for demotion if it had enough GPU hits."""
        # recover the store key and clear gpu block tracking
        pool_key = self._gpu_to_pool.pop(gpu_key, None)
        hits = self._gpu_hits.pop(gpu_key, 0)
        if pool_key is None:
            return  # skip untracked prompt keys
        self.mooncake_stats.write_back_offered_blocks += 1
        # reuse-aware: skip blocks with fewer GPU hits than write_back_min_hits
        if hits < self.options.write_back_min_hits:
            self.mooncake_stats.write_back_skipped_cold_blocks += 1
            return
        # defer the transfer so this step can batch its demotions
        self._pending_demotions.append(pool_key)

    # bind the worker's store and hardware links
    def bind_runtime(self, worker):
        self._bind_service(len(worker.engine.workers), worker.env, worker.engine)
        self.host_link = worker.hardware_context.link(worker.device.host_link)
        self.network_link = worker.hardware_context.link(worker.nettype)

    # select external prefix hits for loading
    def get_num_new_matched_tokens(
        self,
        req: Request,
        num_computed_tokens: int,
    ) -> int:
        # probe prompt keys only on workers that can load
        if self.config.kv_role == "kv_producer":
            return 0
        keys = self._keys_for_request(req)
        self._request_keys[req.id] = keys
        if not keys:
            return 0
        # count queried tokens and the locally cached prefix
        self.mooncake_stats.cache_query_tokens += len(keys) * self.block_size
        local_gpu_tokens = max(0, int(num_computed_tokens))
        if local_gpu_tokens:
            self.mooncake_stats.local_gpu_hit_tokens += local_gpu_tokens
        local_gpu_blocks = min(len(keys), local_gpu_tokens // self.block_size)
        # hbf-plus: map gpu keys to store keys and count local hits for eviction
        if self._write_back:
            gpu_keys = list(req.input_cache_keys)[: len(keys)]
            for index, (gpu_key, pool_key) in enumerate(zip(gpu_keys, keys)):
                self._gpu_to_pool[gpu_key] = pool_key
                if index < local_gpu_blocks:
                    self._gpu_hits[gpu_key] = self._gpu_hits.get(gpu_key, 0) + 1
        # probe the remaining prefix for contiguous ready blocks
        hit = self.service.store.lookup(
            keys[local_gpu_blocks:],
            now=self.simulation_time,
            stats=self.mooncake_stats,
        )
        if hit.hit_blocks <= 0:
            return 0
        hit_keys = list(hit.keys)
        hit_tokens = hit.hit_blocks * self.block_size
        # on a full hit, vLLM leaves the trailing block for prefill to compute
        if self._aligned and local_gpu_tokens + hit_tokens >= req.prefill_len:
            capped_total_blocks = max(0, (req.prefill_len - 1) // self.block_size)
            capped_external_blocks = max(
                0,
                capped_total_blocks - local_gpu_blocks,
            )
            hit_keys = hit_keys[:capped_external_blocks]
            hit_tokens = capped_external_blocks * self.block_size
        # cap external hits at the remaining prefill tokens
        external_tokens = min(
            hit_tokens,
            max(0, req.prefill_len - local_gpu_tokens),
        )
        if external_tokens <= 0:
            return 0
        external_blocks = external_tokens // self.block_size
        hit_keys = hit_keys[:external_blocks]
        # count the prefix at its slowest hit tier and queue the load
        if hit.tier != "memory":
            self.mooncake_stats.mooncake_disk_hit_tokens += external_tokens
        else:
            self.mooncake_stats.mooncake_memory_hit_tokens += external_tokens
        self._pending_loads[req.id] = {
            "keys": hit_keys,
            "tier": hit.tier,
            "tokens": external_tokens,
            "blocks": external_blocks,
        }
        return external_tokens

    # set the delayed block release callback
    def set_block_releaser(self, releaser) -> None:
        self._block_releaser = releaser

    # drop the request's pending load
    def discard_load(self, req: Request) -> None:
        self._pending_loads.pop(req.id, None)

    # update prefill accounting after external allocation
    def update_state_after_alloc(
        self,
        req: Request,
        blocks: list[Any],
        num_external_tokens: int,
    ) -> None:
        if num_external_tokens:
            # count cached tokens and full blocks up to the prompt length
            req.cached_prefill_tokens = min(
                req.prefill_len,
                req.cached_prefill_tokens + num_external_tokens,
            )
            req.cached_prefill_blocks = min(
                req.prefill_len // self.block_size,
                req.cached_prefill_blocks + num_external_tokens // self.block_size,
            )
            # record remaining prefill work and block reuse
            req.effective_prefill_tokens = max(
                0,
                req.prefill_len - req.cached_prefill_tokens,
            )
            req.reuse_hit_blocks = req.cached_prefill_blocks
            req.reuse_miss_blocks = max(
                0,
                req.prefill_len // self.block_size - req.reuse_hit_blocks,
            )

    # assemble step transfers and preemption metadata
    def build_connector_meta(self, scheduler_output: Any) -> KVConnectorMetadata:
        loads: list[ConnectorTransferPlan] = []
        saves: list[ConnectorTransferPlan] = []
        can_save = self.config.kv_role in {"kv_producer", "kv_both", None}
        # paged scheduled lists new requests only
        # running also covers existing requests with another prefill chunk this step
        requests = getattr(
            scheduler_output, "running", getattr(scheduler_output, "scheduled", [])
        )
        for req in requests or []:
            # turn each pending load into a plan and track async receives
            load_info = self._pending_loads.pop(req.id, None)
            if load_info is not None:
                load_plan = self._build_load_plan(req, load_info)
                loads.append(load_plan)
                if load_plan.async_transfer:
                    self._pending_async_loads.update(load_plan.request_ids)
            # check the role and admission policy, with write_back handled on eviction
            if not can_save:
                continue
            if self.options.admission_policy == "never" or self._write_back:
                continue
            if self.options.save_policy in {"mooncake", "once"}:
                # reference policy saves at most once per request, at prefill completion
                # skip the save if this step loads from the store
                if not req.is_prefill or req.id in self._saved_request_ids:
                    continue
                if req.num_computed_tokens + req.step_tokens < req.prefill_len:
                    continue
                if load_info is not None:
                    continue
            # build a save for eligible keys and track async puts
            save_keys = self._keys_for_request(req)
            if not save_keys:
                continue
            plan = self._build_save_plan(req, save_keys)
            if plan is None:
                continue
            self._saved_request_ids.add(req.id)
            saves.append(plan)
            if plan.async_transfer:
                self._pending_async_puts.update(plan.request_ids)
        # send transfer plans and preempted request ids to the worker
        preempted = [req.id for req in getattr(scheduler_output, "preempted", []) or []]
        return KVConnectorMetadata(
            connector_name=self.name,
            loads=loads,
            saves=saves,
            preempted_request_ids=preempted,
        )

    # issue external loads and return the step wait
    def start_load_kv(self) -> float:
        latency = 0.0
        # hbf-plus: overlap_loads issues loads together and waits for the slowest
        # otherwise loads run back to back (TokenSim)
        overlap = self.options.overlap_loads
        for plan in self._own_plans(self._metadata.loads):
            keys = self._pool_keys_from_plan(plan)
            # start store reads after path latency and any previous serial loads
            disk_latency = self.service.store.get(
                keys,
                plan.tier,
                now=self.simulation_time,
                initial_delay=plan.latency if overlap else latency + plan.latency,
                stats=self.mooncake_stats,
                channel=self.config.kv_rank,
            )
            # store.get supplies disk_latency, _link_seconds supplies local pcie link_s
            # add path latency to the longer of the overlapping read and link times
            done = plan.latency + max(disk_latency, plan.extra.get("link_s", 0.0))

            before = latency
            latency = max(latency, done) if overlap else latency + done
            # record the added step wait, which equals done for a serial load
            self._record_plan(plan, done, latency - before, "load")
        # load_async with transfer_overlap reports pending jobs and zero step wait
        if self.options.load_async and self.options.transfer_overlap:
            self.mooncake_stats.pending_async_jobs += len(self._metadata.loads)
            return 0.0
        return latency

    # record transfer time and incremental step wait
    def _record_plan(self, plan, latency: float, blocking_latency: float, kind: str):
        """Record a load or save plan and its share of the step in both stats."""
        self.stats.record_transfer(
            blocks=plan.blocks,
            bytes_=plan.bytes,
            latency=latency,
            kind=kind,
            blocking_latency=blocking_latency,
        )
        # with transfer_overlap, async plans add zero to mooncake wait totals
        self.mooncake_stats.record_transfer(
            bytes_=plan.bytes,
            latency=latency,
            kind=f"store_{kind}",
            blocking_latency=(
                0.0
                if plan.async_transfer and self.options.transfer_overlap
                else blocking_latency
            ),
        )
        # sample the transferred pool keys
        self.mooncake_stats.record_pool_keys(plan.keys)

    # decide whether pending puts delay block release
    def request_finished(
        self,
        req: Request,
        block_ids: list[int],
    ) -> tuple[bool, dict[str, Any] | None]:
        if req.id in self._pending_async_puts:
            self._delayed_releases[req.id] = (req, list(block_ids))
            return True, {"pending_async_put": True}
        self._forget_request(req.id)
        return False, None

    # return finished requests with pending async transfers
    def get_finished(
        self,
        finished_req_ids: set[int],
    ) -> tuple[set[int], set[int]]:
        finished_sending = set(finished_req_ids) & self._pending_async_puts
        finished_recving = set(finished_req_ids) & self._pending_async_loads
        return finished_sending, finished_recving

    # report pending async transfers as worker completions
    def build_connector_worker_meta(self) -> KVConnectorWorkerMetadata:
        meta = super().build_connector_worker_meta()
        if self._pending_async_loads:
            meta.finished_recving.update(self._pending_async_loads)
        if self._pending_async_puts:
            meta.finished_sending.update(self._pending_async_puts)
        return meta

    # retire completed transfers and release delayed blocks
    def update_connector_output(
        self,
        worker_output: KVConnectorWorkerMetadata,
    ) -> None:
        # match worker completions to pending loads and puts
        completed_loads = self._pending_async_loads.intersection(
            worker_output.finished_recving
        )
        releasable = self._pending_async_puts.intersection(
            worker_output.finished_sending
        )
        # clear completed ids and reduce the pending job count
        self._pending_async_loads.difference_update(completed_loads)
        self._pending_async_puts.difference_update(releasable)
        self.mooncake_stats.pending_async_jobs = max(
            0,
            self.mooncake_stats.pending_async_jobs
            - len(completed_loads)
            - len(releasable),
        )
        # release blocks deferred until put completion and drop request state
        for req_id in releasable:
            delayed = self._delayed_releases.pop(req_id, None)
            if delayed is None or self._block_releaser is None:
                self._forget_request(req_id)
                continue
            req, block_ids = delayed
            self._block_releaser(req, block_ids)
            self._forget_request(req_id)
        super().update_connector_output(worker_output)

    # clear connector state for preempted requests
    def handle_preemptions(self, meta: KVConnectorMetadata) -> None:
        super().handle_preemptions(meta)
        # readmission rebuilds state for recomputation
        for req_id in meta.preempted_request_ids:
            self._forget_request(req_id)

    # decide when to clear released request state
    def on_request_released(self, req: Request) -> None:
        if req.id in self._pending_async_puts:
            # update_connector_output clears state on async put completion
            return
        self._forget_request(req.id)

    # clear keys, pending load, and save marker
    def _forget_request(self, req_id: int) -> None:
        self._keys_cache.pop(req_id, None)
        self._request_keys.pop(req_id, None)
        self._pending_loads.pop(req_id, None)
        self._saved_request_ids.discard(req_id)

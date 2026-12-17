"""hbf-plus: swappable KV, flash and expert policies for HBF studies (docs/hbf-plus.md).

Flow: request trace -> scheduler -> step latency -> KV store and flash tier -> metrics.

Modules in this package:

* ``eviction``: eviction orders for the store's tiers (LRU, FIFO, LFU, MRU,
  FILO, ARC, S3-FIFO).
* ``admission``: flash admission rules and the drive-writes-per-day budget.
* ``moe``: expert load vectors and EPLB placement.
* ``deepseek_eplb``: DeepSeek's Expert Parallelism Load Balancer, vendored
  verbatim (MIT).
* ``weights``: model weights held in HBF instead of HBM.
* ``shared_stacks``: weights that share the KV tier's HBF stacks (capacity and
  read lane).
* ``write_buffer``: the bounded memory of asynchronous KV writes in flight.
* ``step_cost``: fixed per-step cost profiles of the analytical latency model
  (``data/step_costs``, docs/step-cost.md).

Hooks in existing TokenSim files carry an ``hbf-plus`` comment
(``git grep -n hbf-plus``):

* Flash tier: ``mooncake/config.py`` (options), ``mooncake/ssd.py`` (policies,
  read reclaim), ``mooncake/media_lanes.py`` (media queue, batched I/O),
  ``flash_log.py`` (erase-unit reclaim), ``flash_planes.py``, ``mooncake/store.py``
  (host-tier order, refused writes), ``mooncake/metrics.py`` and
  ``storage/metrics.py`` (counters).
* Write path: ``kv_transfer/connectors/block_store/core.py``, ``plans.py``,
  ``paths.py`` (access path) and ``saves.py`` (write-back, asynchronous saves and their write buffer, access
  path, overlapped loads), with the GPU-eviction callback in
  ``block/kv_cache_manager.py`` and ``llm/llm_scheduler.py``.
* Weights in HBF: ``config/cache_config.py``, ``config/cluster_config.py`` and
  ``llm/engine/worker.py``, and ``storage/config.py`` and ``storage/factory.py``
  (``offload.reserved_bytes``, the tier capacity the weights take).
* MoE: ``config/parallel_config.py``, ``moe/config.py``, ``moe/placement.py``,
  ``moe/routing.py`` and ``latency/operator_table/composition.py`` (Zipf
  routing, EPLB replicas), and ``operator_data/workload.py`` (the
  distinct-expert fix).
* Results and command line: ``reporting/export.py``, ``results.py`` and
  ``cli/arguments.py``, ``cli/configuration.py``, ``cli/run.py``.
* Step cost: ``operator_data/analytical/gpu.py`` (per-table and per-operator
  launches), ``latency/operator_table/composition.py`` and ``parallel.py``
  (all-reduce saving, floor and exposure), ``latency/operator_table/backend.py``
  (ragged attention, the profile in ``describe``), ``latency/speculative.py``,
  ``hardware/context.py`` (the catalog), ``config/simulation.py``,
  ``cli/hbfplus_arguments.py`` and ``llm/engine/worker.py``.
* Measured all-reduce: ``comm/collectives.py``, ``comm/collective_types.py``,
  ``hardware/topology.py``, ``latency/operator_table/communication.py`` and
  ``data/topologies/links.yaml`` (the topology ``hgx_b200_8x_xdr_measured``).
"""

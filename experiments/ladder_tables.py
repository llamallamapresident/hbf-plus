"""Measured B200 kernel tables (vLLM, SGLang and TensorRT-LLM, under data/operator_data/b200_sxm) for kernel_ladder.py.

    kernel_floor        the shortest measured GEMM or attention kernel
    fastest             the fastest engine for one table query
    efficiency_fit      the HBM efficiency the HBM-bound decode rows imply
"""

from __future__ import annotations

from dataclasses import dataclass

from TokenSim.operator_data.lookup import MissingOperatorDataError, OperatorLookup
from TokenSim.operator_data.workload import work_for_table

DEVICE = "b200_sxm"
ENGINES = ("vllm", "sglang", "trtllm")
# Single-GPU kernel tables. The collective and expert-parallel tables time
# multi-GPU operations, and the MoE and module tables fused layers.
KERNEL_TABLES = ("gemm", "generation_attention", "context_attention")
# A row is HBM-bound decode work when it moves at least this many bytes:
# kernels this large spend at most a few percent of their time on fixed cost.
FIT_MIN_BYTES = 8e6
FIT_MAX_GEMM_ROWS = 64  # decode batches; GEMMs with m <= 64 are HBM-bound
# The Qwen3-32B TP8 attention shape: 8 query heads, 1 KV head of 128.
ATTENTION_SHAPE = {"num_heads": 8, "num_kv_heads": 1, "head_dim": 128}


@dataclass(frozen=True)
class KernelFloor:
    latency_us: float
    engine: str
    table: str
    row: dict
    engine_minima: dict  # engine -> (latency_us, table, row)


@dataclass(frozen=True)
class EfficiencyFit:
    """t = intercept_us + bytes / (peak x efficiency), by least squares."""

    efficiency: float
    intercept_us: float
    rows: int
    largest: tuple  # (bytes, latency_us, engine, key) of the largest rows


_CACHE: dict = {}  # (function, id(hw), args) -> (hw, result)


def cached(function):
    """Remember a table scan per hardware context (the tables do not change)."""

    def wrapper(hw, *args):
        """The cached result for this hardware context and arguments."""
        key = (function.__name__, id(hw), args)
        if key not in _CACHE or _CACHE[key][0] is not hw:
            _CACHE[key] = (hw, function(hw, *args))
        return _CACHE[key][1]

    wrapper.__name__ = function.__name__
    wrapper.__doc__ = function.__doc__
    return wrapper


def packages(hw) -> dict:
    """Each engine's B200 operator package."""
    return {engine: hw.operator_package(DEVICE, engine) for engine in ENGINES}


def lookups(hw) -> dict:
    """Each engine's operator lookup."""
    return {engine: OperatorLookup(package) for engine, package in packages(hw).items()}


@cached
def kernel_floor(hw) -> KernelFloor:
    """The shortest single-GPU kernel any engine's B200 table measures."""
    minima = {}
    for engine, package in packages(hw).items():
        best = None
        for table in KERNEL_TABLES:
            for row in package.tables.get(table, ()):
                if best is None or row["latency_us"] < best[0]:
                    best = (row["latency_us"], table, row)
        minima[engine] = best
    engine = min(minima, key=lambda name: minima[name][0])
    latency, table, row = minima[engine]
    return KernelFloor(latency, engine, table, dict(row), minima)


def fastest(engine_lookups: dict, table: str, key: dict) -> tuple[float, str]:
    """(latency_us, engine) of the fastest engine whose table answers ``key``."""
    best = None
    for engine, lookup in engine_lookups.items():
        try:
            result = lookup.lookup(table, key)
        except MissingOperatorDataError:
            continue
        if best is None or result.latency_us < best[0]:
            best = (result.latency_us, engine)
    if best is None:
        raise MissingOperatorDataError(
            table, key, "no engine table answers", kind="table_absent"
        )
    return best


def least_squares(points: list[tuple[float, float]], peak: float) -> tuple:
    """Fit t = a + bytes / (peak x e) to (bytes, t_us); returns (e, a)."""
    n = len(points)
    mean_x = sum(x for x, _ in points) / n
    mean_y = sum(y for _, y in points) / n
    sxx = sum((x - mean_x) ** 2 for x, _ in points)
    sxy = sum((x - mean_x) * (y - mean_y) for x, y in points)
    slope = sxy / sxx  # us per byte
    return 1e6 / (slope * peak), mean_y - slope * mean_x


def _envelope(hw, table: str, keep) -> dict:
    """Fastest measured row per shape over the engines, for rows ``keep`` accepts."""
    best = {}
    for engine, package in packages(hw).items():
        for row in package.tables.get(table, ()):
            key = keep(row)
            if key is None:
                continue
            if key not in best or row["latency_us"] < best[key][0]:
                best[key] = (row["latency_us"], engine, row)
    return best


def _decode_gemm(row):
    """A bf16 decode GEMM row's (m, n, k), or None for other rows."""
    if row["dtype"] != "bf16" or row["m"] > FIT_MAX_GEMM_ROWS:
        return None
    return (row["m"], row["n"], row["k"])


def _decode_attention(row):
    """A bf16 decode-attention row of the Qwen3-32B TP8 shape as (batch, context), or None."""
    shape = {name: row[name] for name in ATTENTION_SHAPE}
    if shape != ATTENTION_SHAPE or row["window_size"]:
        return None
    if row["attn_dtype"] != "bf16" or row["kv_cache_dtype"] != "bf16":
        return None
    return (row["batch_size"], row["context_len"])


@cached
def efficiency_fit(hw, table: str) -> EfficiencyFit:
    """HBM efficiency of the fastest engine on HBM-bound decode rows of ``table`` of at least FIT_MIN_BYTES.
    gemm: bf16 rows with m <= 64; generation_attention: the Qwen3-32B TP8 shape in bf16.
    """
    keep = _decode_gemm if table == "gemm" else _decode_attention
    peak = hw.device(DEVICE).memory_bandwidth_bytes_per_s.value
    points = []
    for latency, engine, row in _envelope(hw, table, keep).values():
        moved = work_for_table(table, row).total_bytes
        if moved >= FIT_MIN_BYTES:
            points.append((moved, latency, engine, row))
    efficiency, intercept = least_squares([(b, t) for b, t, *_ in points], peak)
    largest = tuple(
        (b, t, engine, {k: v for k, v in row.items() if k != "source_id"})
        for b, t, engine, row in sorted(points, key=lambda p: p[0])[-3:]
    )
    return EfficiencyFit(efficiency, intercept, len(points), largest)

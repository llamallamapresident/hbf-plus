"""Kernel optimization ladder for one Qwen3-32B TP8 decode step on the B200.

    python experiments/step_breakdown.py --ladder

Each rung adds one production optimization to the one before it and prices
the decode step on the full-HBM (8 TB/s) and half-HBM (4 TB/s) packages:

    0  as upstream          hgx_b200_8x_xdr and the analytical model
    1  measured all-reduce  hgx_b200_8x_xdr_measured (fitted to vLLM's table)
    2  CUDA graphs          the 3 us per-kernel launch becomes the shortest
                            measured kernel (ladder_tables.kernel_floor)
    3  production fusion    the kernels TensorRT-LLM launches per layer
                            (LAYER_KERNELS), each charged one floor
    4  fastest engine       GEMMs, attention and all-reduce at the fastest of
                            the measured vLLM, SGLang and TensorRT-LLM tables
    5  measured efficiency  rung 4 with the HBM efficiency the tables imply
    6  speed of light       bytes / peak HBM bandwidth, no fixed cost

Rungs 0 and 1 are the backend's own step (step_breakdown.step_parts). The
other rungs reuse its operators and bytes. A measured kernel's time on the
stock B200 (7.7 TB/s) splits into its HBM time, bytes / (7.7 TB/s x e), and a
fixed rest; on a package of bandwidth B it takes the same fixed rest plus
bytes / (B x e). Rung 4 uses the analytical model's e (0.8), rung 5 the
fitted one. The elementwise kernels have no measured tables and keep the
analytical bytes at their 0.7 efficiency.

Assumptions a reader should check:
- Fusion (rung 3) changes the kernel count only; every rung moves the bytes
  of the analytical model's operators, so fused kernels keep their inputs'
  and outputs' traffic.
- A measured attention row times both kernels TensorRT-LLM launches for it
  (the KV-cache write and the decode kernel); if it times only the decode
  kernel, rungs 4 and 5 miss one floor per layer.
- The half-HBM package exists in no table: rungs 4 and 5 scale only the HBM
  part of each measured kernel.
"""

from __future__ import annotations

from dataclasses import dataclass

import ladder_tables
import step_breakdown
from TokenSim.operator_data.analytical import Calibration

RUNGS = (
    "as upstream",
    "measured all-reduce",
    "CUDA graphs",
    "production fusion",
    "fastest engine",
    "measured efficiency",
    "speed of light",
)
REFERENCE_RUNG = 4  # the best measured engine
RECOMMENDED_RUNG = 5
MEASURED_OPS = ("qkv", "o", "gate_up", "down", "attention", "lm_head")

# Kernels TensorRT-LLM 1.3.0rc20 (the version of the TensorRT-LLM tables)
# launches per Qwen3 decoder layer in bf16 on the B200, without the two
# all-reduces: (kernel, measured operator that times it, source).
TRTLLM = (
    "https://github.com/NVIDIA/TensorRT-LLM/blob/"
    "c25c23f71786bad54d192893d696ce8043426eca/"
)
NORM = TRTLLM + "tensorrt_llm/_torch/modules/rms_norm.py#L197"
LAYER_KERNELS = (
    ("residual add + RMSNorm", None, NORM),
    ("QKV GEMM", "qkv", TRTLLM + "tensorrt_llm/_torch/models/modeling_qwen3.py#L28"),
    (
        "QK-norm + RoPE",
        None,
        TRTLLM + "tensorrt_llm/_torch/modules/qk_norm_attention.py#L265",
    ),
    (
        "QKV preprocessing (KV-cache write)",
        "attention",
        TRTLLM + "cpp/tensorrt_llm/kernels/xqaDispatcher.cpp#L405",
    ),
    (
        "trtllm-gen decode attention",
        "attention",
        TRTLLM + "cpp/tensorrt_llm/kernels/xqaDispatcher.cpp#L542",
    ),
    ("O GEMM", "o", TRTLLM + "tensorrt_llm/_torch/models/modeling_qwen3.py#L28"),
    ("residual add + RMSNorm", None, NORM),
    ("gate-up GEMM", "gate_up", TRTLLM + "tensorrt_llm/_torch/modules/gated_mlp.py"),
    ("SwiGLU", None, TRTLLM + "tensorrt_llm/_torch/modules/gated_mlp.py#L156"),
    ("down GEMM", "down", TRTLLM + "tensorrt_llm/_torch/modules/gated_mlp.py"),
)
HEAD_KERNELS = (
    (
        "residual add + RMSNorm",
        None,
        TRTLLM + "tensorrt_llm/_torch/models/modeling_qwen3.py#L266",
    ),
    ("LM-head GEMM", "lm_head", None),
)


@dataclass(frozen=True)
class Rung:
    total_us: float
    hbm_us: float  # time proportional to HBM bytes
    kernels: int  # per step, all-reduces included
    parts: dict  # fixed cost by source, in us

    @property
    def fixed_us(self) -> float:
        return self.total_us - self.hbm_us


@dataclass(frozen=True)
class Op:
    count: int
    table: str
    key: dict
    name: str
    bytes: float
    compute_us: float
    memory_us: float  # analytical HBM time on the package
    efficiency: float  # the analytical model's HBM efficiency for the op


class Ladder:
    """Every rung for one batch and context, on both packages."""

    def __init__(self, hw, batch: int, context: int):
        self.hw, self.batch, self.context = hw, batch, context
        self.floor = ladder_tables.kernel_floor(hw)
        self.lookups = ladder_tables.lookups(hw)
        self.fits = {
            table: ladder_tables.efficiency_fit(hw, table)
            for table in ("gemm", "generation_attention")
        }
        stock = hw.device(ladder_tables.DEVICE)
        self.stock_bandwidth = stock.memory_bandwidth_bytes_per_s.value
        self.winners: dict[str, str] = {}
        self.rungs = {
            package: self._rungs(package) for package in step_breakdown.PACKAGES
        }

    # -- per package --------------------------------------------------------

    def _rungs(self, package: str) -> list[Rung]:
        upstream = step_breakdown.decode_backend(self.hw, "upstream", package)
        fitted = step_breakdown.decode_backend(self.hw, "fitted", package)
        ops = self.operators(fitted)
        bandwidth = fitted.device.memory_bandwidth_bytes_per_s.value
        layers = fitted.layers_local
        calls = fitted.layers_local + fitted.dense_layers_local
        rungs = [self._backend_rung(b) for b in (upstream, fitted)]
        allreduce = rungs[1].parts["all-reduces"]
        floor = self.floor.latency_us
        analytical = sum(op.count * max(op.compute_us, op.memory_us) for op in ops)
        hbm = sum(op.count * op.memory_us for op in ops)
        kernels = sum(op.count for op in ops)
        rungs.append(
            self._rung(
                analytical, hbm, kernels + calls, kernels * floor, allreduce, "floors"
            )
        )
        fused = len(LAYER_KERNELS) * layers + len(HEAD_KERNELS)
        rungs.append(
            self._rung(
                analytical, hbm, fused + calls, fused * floor, allreduce, "floors"
            )
        )
        message = self.batch * fitted.model.hidden_size * fitted.activation_bytes
        for efficiencies in (None, self.fitted_efficiencies()):
            rungs.append(
                self._measured_rung(
                    ops, bandwidth, efficiencies, layers, calls, message
                )
            )
        light = sum(op.count * op.bytes for op in ops) / (bandwidth * 1e-6)
        rungs.append(Rung(light, light, 0, {}))
        return rungs

    def _backend_rung(self, backend) -> Rung:
        parts = step_breakdown.step_parts(backend, self.batch, self.context)
        hbm = sum(parts[name] for name in step_breakdown.HBM_PARTS)
        kernels = sum(op[0] for op in step_breakdown.operators(backend, 1, 0))
        calls = backend.layers_local + backend.dense_layers_local
        fixed = {
            "launches": parts["launches"],
            "all-reduces": parts["allreduce"],
            "compute above HBM": parts["compute"] + parts["overhead"],
        }
        return Rung(parts["total"], hbm, kernels + calls, fixed)

    @staticmethod
    def _rung(analytical, hbm, kernels, floors, allreduce, label) -> Rung:
        parts = {label: floors, "all-reduces": allreduce}
        parts["compute above HBM"] = analytical - hbm
        return Rung(analytical + floors + allreduce, hbm, kernels, parts)

    def operators(self, backend) -> list[Op]:
        bandwidth = backend.device.memory_bandwidth_bytes_per_s.value * 1e-6
        result = []
        for count, table, key, name in step_breakdown.operators(
            backend, self.batch, self.context
        ):
            estimate = backend.analytical.estimate(
                table, key, backend.device, Calibration(), gated=backend.model.gated
            )
            result.append(
                Op(
                    count,
                    table,
                    key,
                    name,
                    estimate.work.total_bytes,
                    estimate.compute_time_us,
                    estimate.memory_time_us,
                    estimate.work.total_bytes / (estimate.memory_time_us * bandwidth),
                )
            )
        return result

    def fitted_efficiencies(self) -> dict:
        return {
            "gemm": self.fits["gemm"].efficiency,
            "generation_attention": self.fits["generation_attention"].efficiency,
        }

    def split(self, op: Op, stock_us: float, bandwidth: float, efficiency=None):
        """(HBM us, fixed us) of a measured kernel on a package of ``bandwidth``.

        ``efficiency`` None keeps the analytical model's efficiency for the op.
        """
        if efficiency is None:
            efficiency = op.efficiency
        stock_hbm = op.bytes / (self.stock_bandwidth * efficiency) * 1e6
        if stock_us < stock_hbm:
            # Faster than the efficiency allows: all of it scales with HBM.
            return stock_us * self.stock_bandwidth / bandwidth, 0.0
        return op.bytes / (bandwidth * efficiency) * 1e6, stock_us - stock_hbm

    def _measured_rung(
        self, ops, bandwidth, efficiencies, layers, calls, message
    ) -> Rung:
        hbm = 0.0
        fixed = {"GEMM": 0.0, "attention": 0.0, "compute above HBM": 0.0}
        for op in ops:
            if op.name in MEASURED_OPS:
                stock_us, engine = ladder_tables.fastest(self.lookups, op.table, op.key)
                self.winners[op.name] = engine
                efficiency = efficiencies and efficiencies[op.table]
                part, rest = self.split(op, stock_us, bandwidth, efficiency)
                hbm += op.count * part
                group = "attention" if op.table == "generation_attention" else "GEMM"
                fixed[group] += op.count * rest
            else:
                hbm += op.count * op.memory_us
                excess = max(op.compute_us, op.memory_us) - op.memory_us
                fixed["compute above HBM"] += op.count * excess
        unmeasured = sum(1 for _, measured, _ in LAYER_KERNELS if measured is None)
        unmeasured = unmeasured * layers + sum(
            1 for _, measured, _ in HEAD_KERNELS if measured is None
        )
        fixed["floors"] = unmeasured * self.floor.latency_us
        key = {
            "dtype": "bf16",
            "operation": "all_reduce",
            "group_size": step_breakdown.TP,
            "nodes": 1,
            "message_bytes": int(message),
        }
        each, engine = ladder_tables.fastest(self.lookups, "collective", key)
        self.winners["all-reduce"] = engine
        fixed["all-reduces"] = calls * each
        kernels = len(LAYER_KERNELS) * layers + len(HEAD_KERNELS) + calls
        return Rung(hbm + sum(fixed.values()), hbm, kernels, fixed)


# -- report -----------------------------------------------------------------


def gap(rung: Rung, light: Rung) -> dict:
    """What separates ``rung`` from speed of light, in us; sums to the difference."""
    items = {"HBM below peak bandwidth": rung.hbm_us - light.total_us}
    items.update({name: value for name, value in rung.parts.items() if value})
    return items


def format_ladder(ladder: Ladder) -> list[str]:
    full, half = ladder.rungs["full"], ladder.rungs["half"]
    reference, light = full[REFERENCE_RUNG], full[-1]
    lines = [
        f"Batch {ladder.batch}, {ladder.context:,} cached tokens per sequence. "
        "Fixed cost and percentages on the full-HBM package.",
        f"{'rung':26}{'full ms':>9}{'half ms':>9}{'half/full':>10}"
        f"{'fixed us':>10}{'kernels':>9}{'of r4':>8}{'of r6':>8}",
    ]
    for index, name in enumerate(RUNGS):
        f, h = full[index], half[index]
        kernels = f"{f.kernels:,}" if f.kernels else "-"
        lines.append(
            f"{index} {name:24}{f.total_us / 1e3:>9.3f}{h.total_us / 1e3:>9.3f}"
            f"{h.total_us / f.total_us:>10.4f}{f.fixed_us:>10,.1f}{kernels:>9}"
            f"{f.total_us / reference.total_us:>8.0%}{f.total_us / light.total_us:>8.0%}"
        )
    best = full[RECOMMENDED_RUNG]
    lines.append(
        f"Rung {RECOMMENDED_RUNG} against speed of light, full HBM "
        f"({best.total_us - light.total_us:,.1f} us):"
    )
    for name, value in gap(best, light).items():
        lines.append(f"  {name:30}{value:>10,.1f} us")
    return lines


def format_sources(ladder: Ladder) -> list[str]:
    floor = ladder.floor
    row = {k: v for k, v in floor.row.items() if k in ("dtype", "m", "n", "k")}
    lines = [
        f"Kernel floor (rung 2): {floor.latency_us:.4f} us, {floor.engine} "
        f"{floor.table} row {row}.",
        "  Shortest kernel per engine: "
        + ", ".join(
            f"{engine} {value[0]:.4f} us"
            for engine, value in floor.engine_minima.items()
        ),
        "Kernels per decoder layer (rung 3, TensorRT-LLM 1.3.0rc20, bf16, B200), "
        "plus two all-reduces:",
    ]
    for name, measured, source in LAYER_KERNELS + HEAD_KERNELS:
        where = f" [timed by measured {measured}]" if measured else ""
        lines.append(f"  {name}{where}: {source or 'one GEMM'}")
    for table, fit in ladder.fits.items():
        largest = ", ".join(
            f"{b / 1e6:,.0f} MB in {t:,.1f} us ({engine}, "
            f"{b / (t * 1e-6 * ladder.stock_bandwidth):.3f})"
            for b, t, engine, _ in fit.largest
        )
        lines.append(
            f"HBM efficiency (rung 5), {table}: {fit.efficiency:.4f} with "
            f"{fit.intercept_us:.2f} us fixed, least squares over {fit.rows:,} "
            f"fastest-engine rows of at least {ladder_tables.FIT_MIN_BYTES / 1e6:.0f} MB."
        )
        lines.append(f"  Largest rows, bytes / time / 7.7 TB/s: {largest}")
    return lines

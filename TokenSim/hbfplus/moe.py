"""Expert load vectors and EPLB placement (hbf-plus).

TokenSim places experts by ``linear`` blocks or ``round_robin``. hbf-plus adds
``eplb``: DeepSeek's Expert Parallelism Load Balancer
(https://github.com/deepseek-ai/EPLB, vendored in ``deepseek_eplb.py``), which
replicates the heaviest experts into spare slots and packs replicas so every
GPU carries a similar load. vLLM and SGLang ship the same algorithm
(``vllm/distributed/eplb``, ``sglang/srt/eplb/eplb_algorithms/deepseek.py``).

EPLB needs a load estimate per expert. Production systems use recent routing
counts; here the estimate is the synthetic routing distribution itself:

* ``uniform``: equal load.
* ``hot`` / ``skew`` / ``burst``: ``hot_expert_fraction`` of tokens on the hot
  experts, the rest spread evenly (TokenSim's existing synthetic routing).
* ``zipf``: expert load proportional to ``1 / rank ** zipf_s`` over a seeded
  random order of experts. Zipf fits of real routing traces are common
  (for example TensorRT-LLM's wide-EP imbalance study, which the old project
  fitted at s of about 1); ``zipf_s = 0`` is uniform.
"""

from __future__ import annotations

import random


def routing_weights(routing, num_experts: int) -> list[float]:
    """Expected share of routed tokens per expert (sums to 1)."""
    if num_experts <= 0:
        return []
    distribution = routing.distribution if routing is not None else "uniform"
    if distribution == "zipf":
        order = list(range(num_experts))
        random.Random(routing.zipf_seed).shuffle(order)
        weights = [0.0] * num_experts
        for rank, expert in enumerate(order, start=1):
            weights[expert] = 1.0 / rank**routing.zipf_s
    elif distribution in {"hot", "skew", "burst"}:
        hot = [e for e in (routing.hot_experts or [0]) if 0 <= e < num_experts] or [0]
        hot_set = set(hot)
        cold = [e for e in range(num_experts) if e not in hot_set] or hot
        weights = [0.0] * num_experts
        for expert in hot:
            weights[expert] += routing.hot_expert_fraction / len(hot)
        for expert in cold:
            weights[expert] += (1.0 - routing.hot_expert_fraction) / len(cold)
    else:
        weights = [1.0] * num_experts
    total = sum(weights)
    return [w / total for w in weights]


def eplb_rank_to_experts(
    weights: list[float], ep_rank_count: int, redundant_experts: int
) -> dict[int, list[int]]:
    """Logical experts held by each EP rank (replicas repeat an expert id)."""
    import torch

    from TokenSim.hbfplus.deepseek_eplb import rebalance_experts

    num_experts = len(weights)
    physical = num_experts + redundant_experts
    if physical % ep_rank_count:
        raise ValueError(
            "eplb needs (num_experts + eplb_redundant_experts) divisible by the EP size"
        )
    load = torch.tensor([weights], dtype=torch.float64)
    # One node and one group selects EPLB's global policy.
    phy2log, _, _ = rebalance_experts(load, physical, 1, 1, ep_rank_count)
    slots = physical // ep_rank_count
    mapping = phy2log[0].tolist()
    return {
        rank: [int(e) for e in mapping[rank * slots : (rank + 1) * slots]]
        for rank in range(ep_rank_count)
    }


def expected_histogram(weights: list[float], route_count: int) -> dict[int, int]:
    """Integer routes per expert by the largest-remainder rule."""
    raw = [w * route_count for w in weights]
    counts = [int(x) for x in raw]
    remainder = route_count - sum(counts)
    order = sorted(range(len(raw)), key=lambda e: raw[e] - counts[e], reverse=True)
    for expert in order[:remainder]:
        counts[expert] += 1
    return {expert: count for expert, count in enumerate(counts) if count}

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
  (for example TensorRT-LLM's wide-EP imbalance study, where s is about 1);
  ``zipf_s = 0`` is uniform.
"""

from __future__ import annotations

import random


def routing_weights(routing, num_experts: int, top_k: int = 1) -> list[float]:
    """Expected share of routed tokens per expert (sums to 1).

    A token picks ``top_k`` distinct experts, so no expert can take more than
    one route per token. Shares above ``1 / top_k`` are capped there and the
    excess spread over the other experts in proportion (``feasible_shares``).
    Uniform routing never reaches the cap.
    """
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
    return feasible_shares([w / total for w in weights], top_k)


def feasible_shares(shares: list[float], top_k: int) -> list[float]:
    """Cap each share at ``1 / top_k`` and rescale the rest to keep the sum 1.

    ``top_k * share`` is then the probability that a token picks the expert,
    the inclusion probability of sampling ``top_k`` experts without
    replacement (the "skewed" inclusion model of arXiv 2611.11036).
    """
    if top_k <= 1 or not shares or top_k >= len(shares):
        return list(shares)
    cap = 1.0 / top_k
    out = list(shares)
    capped = [False] * len(out)
    while True:
        over = [i for i, s in enumerate(out) if not capped[i] and s > cap]
        if not over:
            return out
        for i in over:
            out[i], capped[i] = cap, True
        free = sum(s for i, s in enumerate(out) if not capped[i])
        if free <= 0:
            return out
        scale = (1.0 - cap * sum(capped)) / free
        out = [s if capped[i] else s * scale for i, s in enumerate(out)]


def active_experts(
    shares: list[float],
    top_k: int,
    copies: dict[int, int],
    experts: list[int],
    tokens: float,
) -> float:
    """Expected distinct experts that ``tokens`` tokens touch on one rank.

    A token picks expert ``e`` with probability ``top_k * shares[e]`` and sends
    it to one of the expert's ``copies[e]`` replicas, so the rank's replica is
    touched by at least one token with probability
    ``1 - (1 - top_k * shares[e] / copies[e]) ** tokens``. Under uniform
    routing with one copy each this is upstream's ``E_local (1 - (1 - k/E)^T)``.
    """
    total = 0.0
    for expert in experts:
        p = min(1.0, top_k * shares[expert] / max(1, copies.get(expert, 1)))
        total += 1.0 - (1.0 - p) ** float(tokens)
    return total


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

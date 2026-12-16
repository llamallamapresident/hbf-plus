"""Expert load shares under each routing distribution, and EPLB placement over them.

Flow stage: expert placement and step latency (MoE operators, HBF-resident experts);
docs/hbf-plus.md and docs/moe.md.
"""

from __future__ import annotations

import json
import random
from functools import lru_cache
from pathlib import Path


@lru_cache(maxsize=8)
def _profile_shares(path: str) -> tuple[float, ...]:
    """Shares from a profile file, sorted from most to least popular."""
    data = json.loads(Path(path).read_text(encoding="utf-8"))
    shares = data["shares"] if isinstance(data, dict) else data
    values = sorted((float(v) for v in shares), reverse=True)
    if not values or min(values) < 0 or sum(values) <= 0:
        raise ValueError(f"routing profile {path} needs nonnegative shares")
    return tuple(values)


def profile_weights(path: str, num_experts: int) -> list[float]:
    """The profile's shares by popularity rank, resampled to ``num_experts``."""
    shares = _profile_shares(path)
    if len(shares) == num_experts:
        return list(shares)
    n = len(shares)
    return [shares[min(n - 1, rank * n // num_experts)] for rank in range(num_experts)]


def routing_weights(routing, num_experts: int, top_k: int = 1) -> list[float]:
    """Expected share of routed tokens per expert under ``routing`` (sums to 1).

    zipf and empirical rank experts in a seeded order; hot is TokenSim's split.
    """
    if num_experts <= 0:
        return []
    distribution = routing.distribution if routing is not None else "uniform"
    if distribution in {"zipf", "empirical"}:
        weights = _ranked_weights(routing, num_experts)
    elif distribution in {"hot", "skew", "burst"}:
        weights = _hot_weights(routing, num_experts)
    else:
        weights = [1.0] * num_experts
    total = sum(weights)
    return feasible_shares([w / total for w in weights], top_k)


def _ranked_weights(routing, num_experts: int) -> list[float]:
    """Zipf or profile weights by popularity rank, over a seeded expert order."""
    order = list(range(num_experts))
    random.Random(routing.zipf_seed).shuffle(order)
    by_rank = (
        profile_weights(routing.profile, num_experts)
        if routing.distribution == "empirical"
        else [1.0 / rank**routing.zipf_s for rank in range(1, num_experts + 1)]
    )
    weights = [0.0] * num_experts
    for rank, expert in enumerate(order):
        weights[expert] = by_rank[rank]
    return weights


def _hot_weights(routing, num_experts: int) -> list[float]:
    """``hot_expert_fraction`` of the load on the hot experts, the rest even."""
    hot = [e for e in (routing.hot_experts or [0]) if 0 <= e < num_experts] or [0]
    hot_set = set(hot)
    cold = [e for e in range(num_experts) if e not in hot_set] or hot
    weights = [0.0] * num_experts
    for expert in hot:
        weights[expert] += routing.hot_expert_fraction / len(hot)
    for expert in cold:
        weights[expert] += (1.0 - routing.hot_expert_fraction) / len(cold)
    return weights


def feasible_shares(shares: list[float], top_k: int) -> list[float]:
    """Cap each share at ``1 / top_k`` and rescale the rest to keep the sum 1.

    ``top_k * share`` is then a token's chance to pick the expert (arXiv 2611.11036).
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
    """Expected distinct experts that ``tokens`` tokens touch among ``experts``.

    A replica is touched with probability ``1 - (1 - k * share / copies) ** tokens``.
    """
    total = 0.0
    for expert in experts:
        p = min(1.0, top_k * shares[expert] / max(1, copies.get(expert, 1)))
        total += 1.0 - (1.0 - p) ** float(tokens)
    return total


def replica_counts(rank_to_experts: dict[int, list[int]]) -> dict[int, int]:
    """Copies of each expert across the EP ranks (EPLB replicas repeat an id)."""
    copies: dict[int, int] = {}
    for experts in rank_to_experts.values():
        for expert in experts:
            copies[expert] = copies.get(expert, 0) + 1
    return copies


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

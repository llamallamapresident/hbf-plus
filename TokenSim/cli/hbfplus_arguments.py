"""Command-line options that hbf-plus adds for MoE routing, placement and step cost."""

from __future__ import annotations


def add_step_cost_arguments(parser) -> None:
    """``--step_cost_profile`` (hbfplus/step_cost.py); None keeps the device's costs."""
    parser.add_argument(
        "--step_cost_profile",
        type=str,
        default=None,
        help=(
            "Fixed per-step cost profile from <data_root>/step_costs (for "
            "example practice or sota); needs --latency_backend analytical."
        ),
    )


def add_moe_arguments(parser) -> None:
    """Expert placement, synthetic or measured routing, and the expert count.

    Defaults (None) keep linear placement, uniform routing and the ``pairs`` count.
    """
    parser.add_argument(
        "--expert_placement_strategy",
        choices=["linear", "round_robin", "eplb"],
        default=None,
        help="Expert-to-rank assignment: contiguous blocks, round-robin, or DeepSeek EPLB.",
    )
    parser.add_argument(
        "--eplb_redundant_experts",
        type=int,
        default=None,
        help="Spare expert slots per EP group for --expert_placement_strategy eplb.",
    )
    parser.add_argument(
        "--moe_routing_distribution",
        choices=["uniform", "skew", "hot", "burst", "zipf", "empirical"],
        default=None,
        help="Synthetic expert routing when requests carry no expert histograms.",
    )
    parser.add_argument(
        "--moe_zipf_s",
        type=float,
        default=None,
        help="Zipf exponent for --moe_routing_distribution zipf (0 is uniform).",
    )
    parser.add_argument(
        "--moe_routing_profile",
        type=str,
        default=None,
        help="JSON expert-popularity profile for --moe_routing_distribution empirical.",
    )
    parser.add_argument(
        "--moe_routing_seed",
        type=int,
        default=None,
        help="Seed of the expert order for zipf and empirical routing.",
    )
    parser.add_argument(
        "--moe_expert_count",
        choices=["pairs", "expected"],
        default=None,
        help=(
            "Experts whose weights an MoE step reads: 'pairs' (TokenSim's "
            "min(local experts, token-expert pairs)) or 'expected' (distinct "
            "experts touched)."
        ),
    )

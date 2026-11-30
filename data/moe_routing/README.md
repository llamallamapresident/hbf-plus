# MoE routing profiles

A routing profile lists the share of token-expert routes that each expert takes, from the most popular expert to the least popular.
`--moe_routing_distribution empirical --moe_routing_profile <file>` reads one, and `--moe_routing_seed` sets the order in which the shares are assigned to expert ids.
`TokenSim/hbfplus/moe.py` (`profile_weights`, `routing_weights`) implements this.

## qwen3_30b_a3b_swe_rebench.json

This profile is derived from the [Qwen3-30B-A3B SWE-rebench top-k router traces](https://huggingface.co/datasets/hanspeterlyngsoeraaschoujensen/qwen3-30b-a3b-swe-rebench-topk-router-traces) at revision `e546f45925c65412ec3b3ff5b281b61e0fc3b6aa`, released under [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/).
The traces record the top-8 experts of every token in 2,000 agentic coding trajectories of `nebius/SWE-rebench-openhands-Qwen3-30B-A3B`, a fine-tune of Qwen3-30B-A3B-Instruct-2507 with 128 routed experts.

Changes made to the source data are as follows.

- Routes were counted in 11 trajectories, 530,722 tokens, chosen with seed 2430.
- Each MoE layer's counts were normalized to shares and sorted from most to least popular.
- The sorted shares were averaged rank by rank over the 48 layers, and expert ids were dropped.

The profile's most popular expert takes 4.3% of routes, against 18.4% for a Zipf distribution with exponent 1.
With the profile, a GPU in an 8-way expert-parallel group touches 8.2, 12.6 and 14.6 of its 16 experts for steps of 16, 64 and 256 tokens, which matches the traces' own 8.1, 12.4 and 14.3.
The ratio of the busiest GPU's routed load to the mean is 1.36 at the median over 400 expert orders, against 1.34 in the traces at the median over layers.
Expert order 308 gives 1.34, and the experiments use it.

The model is a proxy for Qwen3-235B-A22B, which also routes each token to 8 of 128 experts.
The only open routing trace of Qwen3-235B-A22B that we found requires accepting access conditions and states no license.

# References

Where every idea in the previous implementation (`cs2430-tokensim-hbf`) and in
this fork came from. PDFs are in `papers/` (kept out of git; run
`references/fetch_papers.sh` to download them again). File names are
`arxiv-<id>.pdf` unless noted.

## The base: TokenSim and "HBF Sucks?"

| Repository | Used for | Paper |
|---|---|---|
| [pku-lemonade/TokenSim](https://github.com/pku-lemonade/TokenSim), branch `hbf` at `ca65c0c` (Oct 14, 2026); the paper's snapshot is `0b8d751` | The simulator this repository forks: paged-attention scheduling, Mooncake KV store connector, pluggable storage backends, HBF-1/HBF-2 GPU variants, MoE routing and expert placement, operator-latency tables | TokenSim (arXiv 2503.08415); HBF Sucks? A Full-Stack Characterization of HBF for KV-Centric LLM Serving (arXiv 2608.11668) |

## Repositories the previous implementation used, with their papers

| Area | Repository (commit) | What was taken from it | Paper |
|---|---|---|---|
| KV cache policies | [sgl-project/sglang](https://github.com/sgl-project/sglang) (v0.5.21 `e00930c5`, v0.5.23 `297e54fd`; this fork reads `aa1fb70`) | HiCache write policies (`write_through`, `write_through_selective` with threshold 2, `write_back`), radix eviction strategies in `mem_cache/evict_policy.py` (LRU, LFU, FIFO, MRU, FILO), the SGLang simulator (`tools/sglang-simulator`) the old storage tier was ported into, EPLB copy | SGLang (arXiv 2312.07104); HiCache design doc (`docs/advanced_features/hicache_design.mdx`) |
| KV offload policies | [vllm-project/vllm](https://github.com/vllm-project/vllm) (old: 0.9.1, `3213796c`; this fork reads `6d779a4`) | ARC and LRU offload policies (`v1/kv_offload/cpu/policies/arc.py`), EPLB integration, routing capture (`enable_return_routed_experts`) | PagedAttention (arXiv 2309.06180) |
| KV cache layer | [LMCache/LMCache](https://github.com/LMCache/LMCache) (v0.5.7.post1 `1181bea5`, 0.3.1) | LRU and ARC eviction controller (watermark 0.8, evict 0.2), local disk backend | LMCache (arXiv 2510.09665) |
| KV store and traces | [kvcache-ai/Mooncake](https://github.com/kvcache-ai/Mooncake) (`dedfbde5`) | Mooncake store semantics (TokenSim's connector), FAST'25 traces | Mooncake (arXiv 2407.00079) |
| Production traces | [alibaba-edu/qwen-bailian-usagetraces-anon](https://github.com/alibaba-edu/qwen-bailian-usagetraces-anon) (`5f7439c5`) | The four two-hour traces (traceA, traceB, coder, thinking) used here and in HBF Sucks? | KVCache Cache in the Wild (arXiv 2506.02634) |
| Agentic traces | [Azure/AzurePublicDataset](https://github.com/Azure/AzurePublicDataset) (tag `ghcp-coding-agent-2026`) | GitHub Copilot coding-agent traces (old kvsim) | Agentic Coding in the Wild (arXiv 2608.00101) |
| Agentic traces | [uw-syfi/TraceLab](https://github.com/uw-syfi/TraceLab) | Coding-agent trace (old kvsim) | TraceLab (arXiv 2606.30560) |
| Workload generator | [alibaba/ServeGen](https://github.com/alibaba/ServeGen) (`d70c8b2d`) | Output-length distributions for MoE request lifetimes | ServeGen (arXiv 2505.09999) |
| MoE routing traces | [HF core12345/MoE_expert_selection_trace](https://huggingface.co/datasets/core12345/MoE_expert_selection_trace) | Per-token expert ids (DeepSeek-R1, Kimi-K2, Qwen3-235B) | Patterns behind Chaos (arXiv 2510.05497) |
| Expert load balancing | [deepseek-ai/EPLB](https://github.com/deepseek-ai/EPLB) (`d52c72d`, vendored here verbatim) | Replicate heavy experts and pack replicas across GPUs | DeepSeek-V3 Technical Report (arXiv 2412.19437) |
| Expert all-to-all | [deepseek-ai/DeepEP](https://github.com/deepseek-ai/DeepEP) (`ebfe47e`, `f6aa38f`) | Dispatch/combine cost model (TokenSim already models DeepEP modes) | DeepSeek-V3 (arXiv 2412.19437); Insights into DeepSeek-V3 (arXiv 2505.09343) |
| Decode profile | [deepseek-ai/profile-data](https://github.com/deepseek-ai/profile-data), [deepseek-ai/open-infra-index](https://github.com/deepseek-ai/open-infra-index) (Day 6) | Calibrated DeepSeek-V3 decode model ("killtest") | DeepSeek-V3 (arXiv 2412.19437) |
| HBF simulator (default device) | [FlashLabAE/HBFSim](https://github.com/FlashLabAE/HBFSim) (MBZUAI, `8ab183c`, MIT) | Default HBF stack: `configs/systems/2hbm-6hbf.cfg` (16 dies x 16 planes, 4 KiB pages, tR 4 us, tPROG 75 us, 512 GiB, 20 W thermal budget, 8 pJ/bit read) | HBFSim: Exploring HBF in Memory Hierarchies for LLMs (arXiv 2610.23503) |
| HBF simulator | [SlugLab/HBFSim](https://github.com/SlugLab/HBFSim) (UCSC, `696cc84`) | Media benchmark probe, MoE routing-trace counting rule | HBFSim: Fast and Faithful Simulation of HBF (arXiv 2609.09800) |
| HBF cost model | [ryeii/When-Is-HBF-Cost-Effective](https://github.com/ryeii/When-Is-HBF-Cost-Effective) (`3b66d8d`) | Break-even "GPU-equivalents per stack" cost rule, 20 W / 8 pJ/bit stack | When Is HBF Cost-Effective for LLM Inference? (arXiv 2611.11036) |
| Cache algorithms | [Thesys-lab/sosp23-s3fifo](https://github.com/Thesys-lab/sosp23-s3fifo) (`6bc49d9`, libCacheSim) | S3-FIFO reference (`libCacheSim/cache/eviction/S3FIFO.c`), ported here | FIFO Queues are All You Need for Cache Eviction (SOSP 2023, `sosp23-s3fifo.pdf`); ARC (FAST 2003, `fast03-arc-megiddo.pdf`) |
| Operator data | [ai-dynamo/aiconfigurator](https://github.com/ai-dynamo/aiconfigurator), ai-dynamo/aisim (`aisimulate` 0.13.0) | Measured operator tables TokenSim ships; the old project compared against AISim | none |
| Team repository | remtbkv/hbftier (`5fe59df`, private) | The old project's trace replay (`hbfreplay`) | none |

## Papers behind device and cost parameters

| Paper | Used for | File |
|---|---|---|
| Characterizing High Bandwidth Flash for LLM Serving (arXiv 2609.39131) | `char_hbf` preset (1 TB/s read, 8 GB/s write, 20/250 us); demote-on-eviction write rule | `arxiv-2609.39131.pdf` |
| FlashAccel (arXiv 2607.10186) | HBF stacks beside HBM, read energy, endurance and retention arithmetic | `arxiv-2607.10186.pdf` |
| SPLASH (arXiv 2609.23816) | 1 TB/s per stack, 8 pJ/bit | `arxiv-2609.23816.pdf` |
| HBFlex (arXiv 2609.18675) | Planes per die, program time, lifetime packing | `arxiv-2609.18675.pdf` |
| FLINT (arXiv 2608.25062) | Weights in HBF, 100K P/E, read-disturb bound | `arxiv-2608.25062.pdf` |
| Exploring HBF for Modern LLM Inference (arXiv 2608.13868) | 80 W stack envelope, all-flash organizations | `arxiv-2608.13868.pdf` |
| HAVEN (arXiv 2603.01175) | The NAND device numbers HBF Sucks? uses | `arxiv-2603.01175.pdf` |
| Lachesis (arXiv 2610.08378) | Lifetime-aware KV placement across HBM and HBF | `arxiv-2610.08378.pdf` |
| Write-aware KV policy for HBF (arXiv 2609.07175) | LRU-K admission for HBF | `arxiv-2609.07175.pdf` |
| When Fancy Eviction Fails (arXiv 2609.28870) | Eviction policies for prefix reuse | `arxiv-2609.28870.pdf` |
| TEMPO (arXiv 2608.13057), vExpert (arXiv 2611.06057), Fiddler (arXiv 2402.07033) | Expert load balancing and expert offload baselines | `arxiv-*.pdf` |
| Dissecting CXL Memory Performance at Scale (arXiv 2409.14317) | `cxl_dram` preset (239 ns, 52 GB/s) | `arxiv-2409.14317.pdf` |
| OCP HBF High-Level Base Die Specification v0.7.0 | Link grades (grade 2: 1.536 TB/s), 4 KiB pages, retention and refresh | `ocp-hbf-spec-v0.7.0.pdf` |
| Micron, "Is HBF All You Need?" (HotInfra 2026) | On-package LPDDR rival, read energy | `hotinfra26-micron-hbf.pdf` |

## IEEE CAL papers (paywalled, obtained manually)

| Paper | Used for | File |
|---|---|---|
| H3: Hybrid Architecture Using HBM and HBF for Cost-Efficient LLM Inference (Ha, Kim, Kim; SK hynix), IEEE CAL 25(1):49-52, 2026, doi [10.1109/LCA.2026.3660969](https://doi.org/10.1109/lca.2026.3660969) | Weights in HBF; 1 TB/s per stack; HBF chained behind HBM (the 8H+4F layout); 160 W stack TDP | `lca26-h3.pdf` |
| Read-Reclaim-Induced Endurance Degradation in HBF for LLM Inference (Choi et al.; SNU), IEEE CAL 25(2):428-431, 2026, doi 10.1109/LCA.2026.3742410 | Read-reclaim bound (10^6 reads, 648 pages/block); weights-in-HBF endurance caveat. Artifact: github.com/INSEONG301/hbf-read-reclaim-artifact | `lca26-read-reclaim.pdf` |
| SETA: Lifecycle-Aware Session Execution Tiering in Agentic LLM Serving with HBF (Park et al.), IEEE CAL 2026 (accepted), doi 10.1109/LCA.2026.3746209 | Counterexample where HBF replaces HBM (mature agentic sessions); 10^6 P/E relaxed-retention SLC; HBF stack at 0.1x an HBM stack | `lca26-seta.pdf` |
| Prompt Caching on Flash: Achieving Memory-Class Latency for LLM Inference (Lee et al.; SK hynix), IEEE CAL 25(2):295-298, 2026, doi 10.1109/LCA.2026.3711675 | Evidence that queue-depth-1 I/O underuses flash (supports batched I/O); SSD DWPD sizing on the Bailian trace | `lca26-prompt-caching-flash.pdf` |

## Found in the earlier project's reading list (added 2026-11-29)

| Paper | Used for | File |
|---|---|---|
| HBF-Sim: An Extensible HBF Simulator for Large-scale GPU Memory Systems (arXiv 2609.29246) | Accel-Sim HBF model; tR 15 us, tPROG 200 us, tBERS 2 ms; 4 KiB request merging; per-channel limits | `arxiv-2609.29246.pdf` |
| HBF-EventLab: Discrete-Event Simulator for Host-Device Coordination in HBF (arXiv 2611.19861) | OCP v0.7.0 transaction model, command credits, 64 B write-fragment assembly; github.com/sjtu-epcc/HBF-EventLab | `arxiv-2611.19861.pdf` |
| Hot-Cold Tiering of HBM and HBF for Agentic LLM Serving (arXiv 2609.25782, IEEE CAL 25(2)) | Closest prior work; write-once-on-eviction, lifetime formula, read-energy sweep | `arxiv-2609.25782.pdf` |
| LaFlash: Capacity-Driven Acceleration for Coding Agent Workflows via QLC-HBF (arXiv 2611.22746) | QLC and relaxed-retention parameters, plane-parallelism requirement | `arxiv-2611.22746.pdf` |
| SlipStream: Enabling HBF for GPU Systems (arXiv 2611.14776, HPCA'27) | 20 us read latency, usage-paced prefetch buffer sizing | `arxiv-2611.14776.pdf` |
| Beyond Capacity: Scalable MoE Inference via HBF with Direct GPU and HBM Paths (arXiv 2608.14333) | Expert reads split across direct and HBM paths | `arxiv-2608.14333.pdf` |
| Trillion-Parameter MoE in a Box (arXiv 2609.15636) | Memory provisioning once weights live in HBF | `arxiv-2609.15636.pdf` |
| Potential Applications of HBF in LLM Serving Systems (arXiv 2608.13127) | Read-mostly residency uses of HBF | `arxiv-2608.13127.pdf` |
| Understanding KV Residency in Production-Scale Agentic LLM Workloads (arXiv 2610.22863) | M365 agentic KV residency statistics (traces not released) | `arxiv-2610.22863.pdf` |
| The Storage View of KV Cache (arXiv 2611.10178) | 11 traces re-hashed to chained 16-token blocks; intra- vs cross-session reuse | `arxiv-2611.10178.pdf` |
| Gandalf: Flash Shall Not Die! (arXiv 2610.30791) | Wear-aware admission of KV to flash | `arxiv-2610.30791.pdf` |
| SARIA: Persistence-Aware KV Caching (arXiv 2610.31169) | Write to flash only if reused after DRAM eviction | `arxiv-2610.31169.pdf` |
| EfficientAgent (arXiv 2609.33762) | Stack-distance sizing of the offload tier for agents | `arxiv-2609.33762.pdf` |
| STRAW: Stress-Aware WL-Based Read Reclaim (arXiv 2501.02517, IEEE CAL) | Read-reclaim granularity; single-page reread tolerance | `arxiv-2501.02517.pdf` |
| Read Disturb Errors in MLC NAND Flash (arXiv 1805.03283) | Read-disturb error growth | `arxiv-1805.03283.pdf` |
| Improving 3D NAND Lifetime by Tolerating Early Retention Loss (arXiv 1807.05140) | Retention models | `arxiv-1807.05140.pdf` |
| Managed-Retention Memory (arXiv 2501.09605, HotOS'25) | Trading retention for read bandwidth in AI memory | `arxiv-2501.09605.pdf` |
| The Five-Minute Rule 40 Years Later (arXiv 2511.03944, ISCA'26) | Break-even interval method; MQSim-Next | `arxiv-2511.03944.pdf` |

## Not yet obtained (paywalled or not on arXiv)

* Kyung, Moon, Cho and Ahn, "High-Bandwidth Flash for KV Caches: Endurance and Performance Implications", IEEE CAL 25(1):210-213, 2026, doi 10.1109/LCA.2026.3695938. Directly on this project's topic.
* "Efficient Long-Context LLM Inference With Sparse Attention Over HBM-HBF Tiered Memory" (SparseTier), IEEE CAL 25(2):415-418, 2026, doi 10.1109/LCA.2026.3737915.
* "HBM-HBF-Centric Memory Pooling Architecture With Custom Base Die", IEEE CAL 25(2):259-262, 2026, doi 10.1109/LCA.2026.3703982.
* Atassi, Zilberman and Awad, "Hardware-Managed Heterogeneous HBM and Flash in LLM Inference Systems", IEEE CAL 25(2):371-374, 2026, doi 10.1109/LCA.2026.3723326 (an open copy may exist at ora.ox.ac.uk).
* Nixon et al., "From Requests to Sessions: A Large-Scale Characterization of Human-Driven Agentic Workloads", Zenodo doi 10.5281/zenodo.23903440 (the FreeInference agentic trace, CC BY 4.0).

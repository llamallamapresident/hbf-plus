# References

Where every mechanism, parameter and dataset in hbf-plus comes from.

PDFs live in `papers/`, which git ignores.
`fetch_papers.sh` downloads the arXiv papers and the other open papers.
The IEEE Computer Architecture Letters (CAL, `lca26-*.pdf`) are paywalled and must be added by hand.

## Code

| Repository (commit) | Used for | Paper |
|---|---|---|
| [pku-lemonade/TokenSim](https://github.com/pku-lemonade/TokenSim), branch `hbf` (`ca65c0c`; the paper's snapshot is `0b8d751`) | The simulator this repository forks | TokenSim (arXiv 2503.08415); HBF Sucks? (arXiv 2608.11668) |
| [sgl-project/sglang](https://github.com/sgl-project/sglang) (`aa1fb70`) | LRU, LFU, FIFO, MRU and FILO priorities (`mem_cache/evict_policy.py`); HiCache `write_through_selective` (threshold 2) and `write_back` | SGLang (arXiv 2312.07104) |
| [vllm-project/vllm](https://github.com/vllm-project/vllm) (`6d779a4`) | ARC offload policy (`v1/kv_offload/cpu/policies/arc.py`); the port is a hybrid with the ARC paper's ghost-hit rule and differs from vLLM by up to 2 points of miss ratio | PagedAttention (arXiv 2309.06180); ARC (FAST 2003) |
| [Thesys-lab/sosp23-s3fifo](https://github.com/Thesys-lab/sosp23-s3fifo) (`6bc49d9`, libCacheSim) | S3-FIFO reference (`S3FIFO.c`); the miss-ratio validation uses pip `libcachesim` 0.3.5, which implements the December 2024 revision | S3-FIFO (SOSP 2023) |
| [deepseek-ai/EPLB](https://github.com/deepseek-ai/EPLB) (`d52c72d`, vendored verbatim) | Expert replication and placement | DeepSeek-V3 (arXiv 2412.19437) |
| [kvcache-ai/Mooncake](https://github.com/kvcache-ai/Mooncake) | Store semantics behind TokenSim's connector; FAST'25 traces | Mooncake (arXiv 2407.00079) |
| [FlashLabAE/HBFSim](https://github.com/FlashLabAE/HBFSim) (MBZUAI, `8ab183c`) | Default HBF stack (`configs/systems/2hbm-6hbf.cfg`); host-driven reclaim (this fork reclaims coarser units with a larger reserve); non-preemptible programs, so reads wait behind them | HBFSim (arXiv 2610.23503) |
| [SlugLab/HBFSim](https://github.com/SlugLab/HBFSim) (UCSC, `696cc84`) | Fixed latency overlapped across outstanding I/O | HBFSim (arXiv 2609.09800) |
| [sjtu-epcc/HBF-EventLab](https://github.com/sjtu-epcc/HBF-EventLab) | Bound on outstanding commands | HBF-EventLab (arXiv 2611.19861) |
| [INSEONG301/hbf-read-reclaim-artifact](https://github.com/INSEONG301/hbf-read-reclaim-artifact) (`0a736a4`) | Read-reclaim rate (10^6 reads per block) | Choi et al., IEEE CAL 25(2) |
| [ryeii/When-Is-HBF-Cost-Effective](https://github.com/ryeii/When-Is-HBF-Cost-Effective) (`3b66d8d`) | Break-even price; reads and programs on one server | arXiv 2611.11036 |

## Traces

| Trace | Source (revision) | License | Used |
|---|---|---|---|
| traceA, traceB, coder, thinking | [alibaba-edu/qwen-bailian-usagetraces-anon](https://github.com/alibaba-edu/qwen-bailian-usagetraces-anon) (`5f7439c5`) | Apache-2.0 | all experiments except CALX, X1 and AGX |
| conversation, toolagent | Mooncake `FAST25-release/traces` (`1d0e4c7`) | Apache-2.0 | CALX, X1 |
| freeinference | [harvardMadsys/freeinference_agentic_trace](https://huggingface.co/datasets/harvardMadsys/freeinference_agentic_trace) (`bb26cf7`) | CC BY 4.0 | CALX, X1 |
| weka | [semianalysisai/cc-traces-weka-062126](https://huggingface.co/datasets/semianalysisai/cc-traces-weka-062126) (`23f152f`) | Apache-2.0 | CALX, X1, AGX |

The Bailian traces are Git Large File Storage (LFS) objects, so [experiments/README.md](../experiments/README.md#setup) downloads them with curl.
`experiments/traces/` converts the other traces, and [experiments/traces/README.md](../experiments/traces/README.md) gives each download command.

Considered but not used: Azure GHCP coding-agent traces and TraceLab (no prefix hashes or text), LMCache agentic traces (text only, no arrival times), ServeGen (distributions only), and the mixture-of-experts (MoE) expert-selection traces on Hugging Face (gated).

## Papers

| Topic | Paper | Used for | File |
|---|---|---|---|
| HBF device | OCP HBF Base Die Specification v0.7.0 | Link grades, 4 KiB pages, host reclaim (it does not mention program suspend) | `ocp-hbf-spec-v0.7.0.pdf` |
| HBF device | Characterizing HBF for LLM Serving (arXiv 2609.39131) | `char_hbf` preset; write on GPU eviction | `arxiv-2609.39131.pdf` |
| HBF device | HBF-Sim (arXiv 2609.29246) | `hbfsim_ecnu` slow-stack preset | `arxiv-2609.29246.pdf` |
| HBF device | Kyung et al., HBF for KV Caches (IEEE CAL 25(1)) | write = read x tR / tPROG; active-KV contrast | `lca26-kyung-hbf-kv.pdf` |
| HBF device | Choi et al., Read-Reclaim-Induced Endurance Degradation (IEEE CAL 25(2)) | Read reclaim; `sandisk_1p6` preset | `lca26-read-reclaim.pdf` |
| HBF device | FLINT (arXiv 2608.25062), SPLASH (arXiv 2609.23816), FlashAccel (arXiv 2607.10186) | 1 TB/s consensus stack, weights in HBF | `arxiv-*.pdf` |
| HBF device | HAVEN (arXiv 2603.01175) | Device numbers HBF Sucks? uses | `arxiv-2603.01175.pdf` |
| Package | H3 (IEEE CAL 25(1)) | HBF chained behind HBM; weights in HBF | `lca26-h3.pdf` |
| Package | HBM-HBF Memory Pooling with Custom Base Die (IEEE CAL 25(2)) | HBF behind HBM | `lca26-hbm-hbf-pooling.pdf` |
| Package | Atassi et al., Hardware-Managed HBM and Flash (IEEE CAL 25(2)) | Replacing HBM outright starves the GPU | `lca26-hw-managed-hbm-flash.pdf` |
| Package | Micron, Is HBF All You Need? (HotInfra 2026) | LPDDR alternative | `hotinfra26-micron-hbf.pdf` |
| KV on HBF | SETA (IEEE CAL, accepted) | Agent sessions on HBF; relaxed-retention SLC; HBF price | `lca26-seta.pdf` |
| KV on HBF | Hot-Cold Tiering (arXiv 2609.25782) | Write KV to HBF only on eviction | `arxiv-2609.25782.pdf` |
| KV on HBF | SparseTier (IEEE CAL 25(2)) | HBF bandwidth does not scale with capacity | `lca26-sparsetier.pdf` |
| KV on HBF | LaFlash (arXiv 2611.22746), HBFlex (arXiv 2609.18675), Lachesis (arXiv 2610.08378) | Retention relaxation; write amplification from mixed KV lifetimes | `arxiv-*.pdf` |
| KV caching | Prompt Caching on Flash (IEEE CAL 25(2)) | Queue depth one underuses flash (batched I/O) | `lca26-prompt-caching-flash.pdf` |
| KV caching | KVCache Cache in the Wild (arXiv 2506.02634) | Bailian traces | `arxiv-2506.02634.pdf` |
| KV caching | From Requests to Sessions (Zenodo 10.5281/zenodo.23903440) | FreeInference trace; 15-minute retention captures most reuse | `zenodo-freeinference-sessions.pdf` |
| KV caching | LMCache (arXiv 2510.09665) | Offload systems | `arxiv-2510.09665.pdf` |
| Cache policy | ARC (FAST 2003), S3-FIFO (SOSP 2023) | Eviction ports | `fast03-arc-megiddo.pdf`, `sosp23-s3fifo.pdf` |
| Cost | When Is HBF Cost-Effective? (arXiv 2611.11036) | Break-even analysis | `arxiv-2611.11036.pdf` |
| Other device | Dissecting CXL Memory (arXiv 2409.14317) | `cxl_dram` preset | `arxiv-2409.14317.pdf` |
| Step cost, practice | vLLM fusion passes (documentation, November 2026); NVIDIA, Blackwell at 1,000 TPS per user (blog, May 2025) | Fusions on by default: all-reduce with RMSNorm, QK-norm with RoPE off | `doc-vllm-fusions.html`, `blog-nvidia-llama4-1000tps.html` |
| Step cost, practice | KernelSight-LM (arXiv 2606.28565) | AIConfigurator's 3 µs per kernel predicts GB200 vLLM decode within 5% | `arxiv-2606.28565.pdf` |
| Step cost, practice | TaxBreak (arXiv 2603.12465), Memory-Bound but Not Bandwidth-Limited (arXiv 2605.30571), FlashInfer (arXiv 2501.01005) | What CUDA graphs remove; decode attention efficiency | `arxiv-*.pdf` |
| Step cost, megakernels | MPK (arXiv 2512.22219), Event Tensor (arXiv 2604.13327), ForgeMegakernel (arXiv 2609.12379), Hazy Research megakernels (blogs, May and September 2025) | `sota` kernel fixed time; Qwen3-32B on B200 at TP1 and TP4 as a check | `arxiv-*.pdf`, `blog-hazy-*.html` |
| Step cost, megakernels | Ada-MK (arXiv 2605.11581), MonoMoE (arXiv 2609.04244), AutoMegaKernel (arXiv 2606.09682), One Megakernel is Not Enough (arXiv 2610.35336) | Where megakernels gain and where they do not | `arxiv-*.pdf` |
| Step cost, collectives | Every µs Matters (arXiv 2607.16100), SiFAR (arXiv 2607.08973), flash-comm (arXiv 2611.06634) | `sota` all-reduce saving and floor | `arxiv-*.pdf` |
| Step cost, collectives | Demystifying NCCL (arXiv 2507.04786); NVIDIA, NCCL 2.27 and one-shot all-reduce with RMSNorm (blogs, July 2025) | NCCL protocols and low-latency kernels | `arxiv-2507.04786.pdf`, `blog-nvidia-*.html` |
| Step cost, overlap | TokenWeave (arXiv 2505.11329), Flux (arXiv 2406.06858), TileLink (arXiv 2503.20313), NanoFlow (arXiv 2408.12757), SubGPU Pipelining (arXiv 2611.14904) | Overlap needs many tokens per step, so `sota` keeps every all-reduce exposed | `arxiv-*.pdf` |
| Step cost, overlap | Ladder Residual (arXiv 2501.06589) | Hides most of the all-reduce, but needs retraining | `arxiv-2501.06589.pdf` |
| Step cost, context | Hybrid JIT-CUDA Graph (arXiv 2604.23467), Parallelization Strategies for Dense LLM Deployment (arXiv 2603.05692) | Read, not used | `arxiv-*.pdf` |

Prices in the cost model (`experiments/analysis/prices.py`) cite SemiAnalysis's AI Cloud TCO model for the B200 GPU-hour ($1.73, the price in use), Capital & Compute's HBM price tracker, StorageReview's VDURA SSD price report, and the AWS Pricing API (p6-b200.48xlarge), which only the rental sensitivity uses.
No HBF price is published, so the central HBF price of $1.55 per GB is this project's own estimate: the HBM3e price divided by 8, after the one-eighth cost ratio in Sandisk's HBF announcement.
Server DRAM costs $40.89 per GB, Capital & Compute's median retail price of new DDR5 registered ECC modules on December 11, 2026, and the NVIDIA DGX B200 datasheet gives the node's 2 TB of host memory.

## Related reading

Not used directly, kept for context: SlipStream (arXiv 2611.14776), Beyond Capacity (arXiv 2608.14333), MoE in a Box (arXiv 2609.15636), Potential Applications of HBF (arXiv 2608.13127), Exploring HBF (arXiv 2608.13868), KV Residency in Agentic Workloads (arXiv 2610.22863), The Storage View of KV Cache (arXiv 2611.10178), Gandalf (arXiv 2610.30791), SARIA (arXiv 2610.31169), EfficientAgent (arXiv 2609.33762), Write-aware KV policy for HBF (arXiv 2609.07175), When Fancy Eviction Fails (arXiv 2609.28870), STRAW (arXiv 2501.02517), Read Disturb in MLC NAND (arXiv 1805.03283), 3D NAND retention (arXiv 1807.05140), Managed-Retention Memory (arXiv 2501.09605), The Five-Minute Rule 40 Years Later (arXiv 2511.03944), TEMPO (arXiv 2608.13057), vExpert (arXiv 2611.06057), Fiddler (arXiv 2402.07033), DeepSeek-V3 insights (arXiv 2505.09343), ServeGen (arXiv 2505.09999), TraceLab (arXiv 2606.30560), Agentic Coding in the Wild (arXiv 2608.00101) and Patterns behind Chaos (arXiv 2510.05497).

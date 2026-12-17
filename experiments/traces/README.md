# Public trace converters

Each converter writes TokenSim's 16-token JSONL under `dataset/external/`, which git ignores.
This file keeps each converter's source, revision, checksums, license, raw schema and conversion rule.
Each section is plain text in docstring style: double backticks mark code, and "this script" means the converter the heading names.
Raw downloads are untrusted data, so run the converters with `python -I`.

## Output format and block expansion (`trace_common.py`)

```text
Shared helpers for converting public LLM serving traces to TokenSim JSONL.

Every converter in this directory writes the open-loop format that
``TokenSim/workload/loaders.py`` reads with ``--workload_type qwen_jsonl``: one
JSON object per line, sorted by ``timestamp`` (seconds from trace start), with
``chat_id``, ``parent_chat_id`` (-1 for none), ``input_length``,
``output_length``, ``type`` ("text"), ``turn`` and ``hash_ids``.
``hash_ids`` holds exactly one id per full 16-token block of the input, and two
requests share a block id only when the trace says their prefixes are
identical up to and including that block.

Expansion rule for a trace whose hash ids cover ``B`` tokens, ``B`` a multiple
of 16: trace block ``g`` (a dense, collision-free integer for the trace's id)
becomes the ``k = B // 16`` engine ids ``g * k + i`` for ``i`` in ``0..k-1``.
Only ids of full 16-token blocks within ``input_length`` are kept, so sharing
is preserved exactly at the trace's granularity. Engine blocks the trace does
not cover (an input tail shorter than ``B``) get fresh ids from ``PAD_BASE``
upwards, which never repeat.

TokenSim requires positive input and output lengths, so rows clamp a zero
length to 1 token; the statistics keep the raw lengths and count those rows.

Raw downloads are untrusted data, so run these scripts with ``python -I``.
```

## Mooncake FAST'25 (`mooncake.py`)

```text
Convert the Mooncake FAST'25 traces to TokenSim's 16-token JSONL format.

    python -I experiments/traces/mooncake.py            # all four traces

Source: https://github.com/kvcache-ai/Mooncake, directory ``FAST25-release``
at commit 1d0e4c7587b57b78a1997be370b349b79828c5dd (the last commit touching
it, 2026-07-03). Download the raw files with

    C=1d0e4c7587b57b78a1997be370b349b79828c5dd
    B=https://raw.githubusercontent.com/kvcache-ai/Mooncake/$C/FAST25-release
    mkdir -p dataset/external/mooncake/raw && cd dataset/external/mooncake/raw
    for f in traces/conversation_trace.jsonl traces/toolagent_trace.jsonl              traces/synthetic_trace.jsonl arxiv-trace/mooncake_trace.jsonl; do
      curl -sSL -o "$(basename $f)" "$B/$f"; done

SHA-256 of the raw files:

    conversation_trace.jsonl  b8cbb061a85206d729d91cdc2981f43c9e0d99209dce588d3af5f7934408b9df
    toolagent_trace.jsonl     48a2db1a13d3bc05e6330140c64f604ba366df20d3c9e128b5c35a01c1fa5f71
    synthetic_trace.jsonl     bd070915a98fc0ed264d7cfef2ce746002eb3076a695ec31ba2674c0111ec131
    mooncake_trace.jsonl      b434f1816a707f4bac697235588184ebc374c9907cb981bb65fb0643471fe711

License: Apache License 2.0 (the repository's LICENSE-APACHE). Attribution:
Qin et al., "Mooncake: Trading More Storage for Less Computation", FAST'25.

Raw schema: ``timestamp`` (ms from trace start), ``input_length``,
``output_length`` and ``hash_ids`` with one remapped id per 512-token block,
covering ceil(input_length / 512) blocks. The ids are positionally encoded
(each id has one predecessor and one position in all four files), and an id
of a partial last block is never reused as a full block and always has the
same tail length, so its full 16-token sub-blocks are shared exactly.

Rule: Mooncake id ``h`` becomes engine ids ``32 * h + i`` (i = 0..31), cut to
input_length // 16 ids. Timestamps become seconds. The traces carry no
session ids, so every request gets ``parent_chat_id = -1`` and ``turn = 1``.
```

## FreeInference agentic (`freeinference_agentic.py`)

```text
Convert the FreeInference agentic trace to TokenSim's 16-token JSONL format.

    python -I experiments/traces/freeinference_agentic.py              # busiest 2 h
    python -I experiments/traces/freeinference_agentic.py         --window-start 2026-08-31T14 --window-hours 2                  # explicit

Source: https://huggingface.co/datasets/harvardMadsys/freeinference_agentic_trace
at revision bb26cf72c9c20f2b05f765d88548156a74d3c253, only the raw session
files ``release/<week>/traces/<day>.jsonl.zst`` and ``manifest.json`` (418 MB
for 16 weeks, 2026-05-17 to 2026-09-05). Download with

    hf download harvardMadsys/freeinference_agentic_trace --repo-type dataset       --revision bb26cf72c9c20f2b05f765d88548156a74d3c253       --include "release/*/traces/*.jsonl.zst" --include "release/*/manifest.json"       --local-dir dataset/external/freeinference_agentic/raw

License: CC BY 4.0. Attribution: Nixon, Tian, Zheng, Gunawi and Yang, "From
Requests to Sessions: A Large-Scale Characterization of Human-Driven Agentic
Workloads", Zenodo, doi:10.5281/zenodo.23903440.

Raw schema: one agent session per line, requests in order, and a subagent
session nested under the tool call that launched it. Each request has
gateway ``start_ms`` (Unix ms), ``provider_tokens`` (provider tokenizer),
``role_tokens`` (o200k_base) and ``block_ids``, chained 16-token block ids of
the o200k_base-tokenized input (tool definitions, system prompt, messages)
with the partial final block dropped. Ids are week-local; each id has a single
predecessor (checked), so equal ids mean equal prefixes within a week.

Rule: input_length is the o200k_base count, sum(role_tokens), which equals
16 * len(block_ids) plus the dropped tail in every request checked. A block id
``b`` of week ``w`` (0-based) becomes ``w * 2**36 + b``. output_length is the
provider's completion count (the only output count released). ``timestamp``
is start_ms minus the window start. ``chat_id`` is the request's ordinal in
the deterministic walk of all files (week, day file, line, request order,
subagents depth-first after the spawning request); ``parent_chat_id`` is the
previous request of the same (sub)session, or the spawning request for a
subagent's first request; ``turn`` is turn_index + 1.

The full trace has 12.8 billion block ids, so the converter writes a window: by
default the aligned two-hour window with the most requests, a load comparable
to a Bailian window. Statistics cover the window and the whole trace; whole-
trace reuse is 1 - distinct/total block ids per week, which equals the hit
count of an unbounded prefix cache for chained ids in any arrival order.
```

## WEKA Claude Code, open loop (`weka.py`)

```text
Convert SemiAnalysis WEKA Claude Code traces to open-loop TokenSim JSONL.

    python -I experiments/traces/weka.py weka_042026     # busiest 2 h, 64 lanes
    python -I experiments/traces/weka.py weka_062126 --window-start-h 20
    python -I experiments/traces/weka.py weka_042026 --window-hours 0   # all

Defaults: 64 lanes, no gap cap, --max-context 131072 and the hour-aligned
two-hour window with the most kept requests (the whole capped weka_042026
timeline is 38,675 requests and 1.6 GB of JSONL, too large for the loader).

Sources (Apache License 2.0, credit Callan Fox / SemiAnalysis):
  weka_042026: huggingface.co/datasets/semianalysisai/cc-traces-weka-042026 at
    ae1ab9b568b8b5896c561692c40a6703cf5f8525, traces.jsonl (657,123,440 bytes,
    sha256 d9e30ba2120d624cb5818a7b19f0150b1181b18ba2e4fe0c05c64218713eed33).
  weka_062126: huggingface.co/datasets/semianalysisai/cc-traces-weka-062126 at
    23f152f6f0f9399a85901b89a6458def0ef16729, traces.jsonl (1,847,151,435 bytes,
    sha256 29b6a19e751ff5230771519aab755f80a0f43a4ba9cf96b72d3a6a437ec99276).
Download each with ``curl -L -o dataset/external/<name>/raw/traces.jsonl
https://huggingface.co/datasets/semianalysisai/<repo>/resolve/<revision>/traces.jsonl``.

Raw schema (as parsed by TokenSim/workload/agentx_support/parser.py): one trace
tree per line with ``block_size`` 64 and ``hash_id_scope`` "local". Requests
of type "n"/"s" carry ``t`` (s from trace start), ``in``, ``out``,
``hash_ids`` (one per full 64-token block, chained within a trace: no id has
two predecessors in the traces checked) and ``api_time``; "subagent" entries
nest their own requests, whose ``t`` is relative to the spawn time when it is
smaller than it (the parser's rule, kept here).

Input length: weka_042026 records a tokenizer count, with hash_ids covering
floor(in / 64) blocks. weka_062126 records ``in`` as 64 * len(hash_ids); its
card says this block count overcounts the real prompt in the heavy
prompt-cache tail by up to about 260K tokens and tracks it 1.00x on average.
No billed token counts are released, so the true length cannot be recovered.
The converter keeps ``in`` (the length the hash ids describe), reports the
over-context counts on it, and the context cap below removes the affected
tail first. Lengths are Claude tokenizer counts.

Rules:
  * Engine ids: each trace's hash ids are interned densely in first-appearance
    order and offset by the distinct-id count of all earlier traces, giving a
    collision-free global block ``g``; ``g`` becomes engine ids 4g..4g+3
    (64 = 4 x 16), cut to input_length // 16, padded with fresh ids where the
    input has a tail shorter than 64 tokens. Hash scope is local, so blocks are
    never shared across traces (cross-session system-prompt reuse is lost).
  * Open-loop timeline: traces are laid out on ``--lanes`` lanes in file order,
    each starting when a lane frees up (the end of its previous trace, i.e.
    last request time plus its api_time), as AgentX's recorded issue mode
    fills a concurrency slot, but without waiting on simulated completions.
    Lane j first opens at j / lanes of the mean trace duration.
    Recorded within-trace gaps are kept unless ``--max-gap`` caps them.
  * ``--max-context`` drops requests whose input plus output exceeds it
    (default 131,072, Qwen3 with YaRN); 0 keeps everything.
  * chat_id is the request's rank in time order. parent_chat_id is the
    previous request of the same stream (main agent or one subagent), or for a
    subagent's first request the last main request issued before the spawn,
    when those are kept. turn is the 1-based index in the stream.
```

## WEKA Claude Code, closed loop (`weka_closed.py`)

```text
Filter the raw WEKA trace trees for closed-loop AgentX replay at 16-token blocks.

    python -I experiments/traces/weka_closed.py weka_062126

TokenSim replays the raw trees with ``--workload_type agentx_weka``
(docs/agentx.md), which keeps each tree's dependencies: a request waits for its
predecessors and then for the recorded gap before it. The replay needs two
changes to the raw file for this study, and this script writes them to
``dataset/external/<name>/<name>_closed_ctx128k_blksz_16.jsonl``.

  * Context cap: requests whose input plus output exceeds ``--max-context``
    (default 131,072, Qwen3 with YaRN) are dropped, the same rule as weka.py.
    A dropped request's time stays in the gap before the stream's next kept
    request, so the replay waits as long as the recording did. A subagent
    without kept requests, or without a kept main-stream request before it
    (the turn that spawns it), is dropped. A tree without kept main-stream
    requests is dropped.
  * Block size: the trees hash 64-token blocks, and TokenSim's AgentX replay
    accepts an engine block only as a multiple of the trace block. Each
    64-token hash ``h`` becomes the 16-token hashes ``4h .. 4h+3`` and the tree
    declares ``block_size`` 16 (trace_common.engine_ids, the open-loop rule).
    Hash scope stays local to the tree, and the replay salts every tree play.

Every kept tree is checked with TokenSim's AgentX parser. Raw downloads are
untrusted data, so run this script with ``python -I``.
```

## Context cap (`cap_context.py`)

```text
Drop requests longer than a model's context window.

    python experiments/traces/cap_context.py IN.jsonl 131072

Writes IN with ``_ctx<cap/1024>k`` before ``_blksz_`` and prints how many
requests it kept. Qwen3-32B serves 131,072 tokens with YaRN scaling, so the
extension's traces keep requests whose input plus output fit in 128K.
```

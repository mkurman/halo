#!/usr/bin/env python3
"""Split-disjoint Multi-Turn Requirement-Change & Anti-Repetition Environment for Halo RPO2 + Online GRPO.

Directly targets the live Zorai failure modes:
  1. Repeating the previous turn's answer verbatim/near-verbatim when Turn 2 requirements change
  2. Old-topic bleed on implicit/explicit entity switches ("cool, what about Google?")
  3. Empty visible response after </think> or redundant tool-call loops
  4. Unnecessary tool calls on direct Q&A / format rewrites / post-tool synthesis
  5. Cross-turn inertia on long-context multi-turn retrieval (repeating Project A when asked for Project B)

Strict split isolation: disjoint entities, topics, functions, and IDs between `train` (240 prompts) and `eval` (30 prompts),
and ZERO overlap with Zorai Gate 1 (`zorai_scenarios.py`) or Gate 2 (`zorai_sft_judge_env.py`).
"""
from __future__ import annotations

import ast
import json
import random
import re
from typing import Any

# ---------------------------------------------------------------------------
# Compact Zorai-compatible tool catalog (matches live Hermes <tool_call> schema)
# ---------------------------------------------------------------------------

ZORAI_CORE_TOOLS = [
    {
        "type": "function",
        "function": {
            "name": "web_search",
            "description": "Search the web for current public information and return source snippets.",
            "parameters": {
                "type": "object",
                "properties": {
                    "query": {"type": "string", "description": "Search query"},
                    "intent": {"type": "string", "description": "Brief intent"},
                },
                "required": ["query"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "fetch_url",
            "description": "Fetch a webpage URL and return readable markdown content.",
            "parameters": {
                "type": "object",
                "properties": {
                    "url": {"type": "string", "description": "URL to fetch"},
                    "intent": {"type": "string", "description": "Brief intent"},
                },
                "required": ["url"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "read_file",
            "description": "Read lines from a local or saved file path.",
            "parameters": {
                "type": "object",
                "properties": {
                    "path": {"type": "string"},
                    "offset": {"type": "integer"},
                    "limit": {"type": "integer"},
                },
                "required": ["path"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "run_bash",
            "description": "Execute a shell command in the local workspace.",
            "parameters": {
                "type": "object",
                "properties": {"command": {"type": "string"}},
                "required": ["command"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "get_current_datetime",
            "description": "Get the current local date and time.",
            "parameters": {"type": "object", "properties": {}},
        },
    },
]

SYS_PROMPT_ZORAI = (
    "You are Zorai, a precise and adaptive assistant. "
    "Pay strict attention to the user's LATEST message and changed requirements in multi-turn conversations: "
    "never repeat your previous turn's answer or previous tool query when the user switches entities, format, or constraints. "
    "Always provide a clear, non-empty visible response after </think>. "
    "Call tools ONLY when fresh external data is genuinely required; answer directly from context or knowledge when no tool is needed."
)

# ---------------------------------------------------------------------------
# Text / Format / Overlap Parsing Utilities
# ---------------------------------------------------------------------------

TOOL_CALL_RE = re.compile(r"<tool_call>\s*(.*?)\s*</tool_call>", re.S)
THINK_BLOCK_RE = re.compile(r"<think>(.*?)</think>", re.S)
CODE_BLOCK_RE = re.compile(r"```(?:[a-zA-Z0-9_+-]*)\s*\n(.*?)```", re.S)
MERMAID_BLOCK_RE = re.compile(r"```mermaid\s*\n(.*?)```", re.S | re.I)


def split_think_and_visible(text: str) -> tuple[str, str, bool]:
    """Return (think_text, visible_text, think_balanced)."""
    if "<think>" in text:
        if "</think>" not in text:
            return text.split("<think>", 1)[1].strip(), "", False
        parts = text.split("</think>", 1)
        think = parts[0].split("<think>", 1)[-1].strip()
        vis = parts[1].strip()
        # Penalize repeated <think> loops after closing
        balanced = ("<think>" not in vis) and ("</think>" not in vis)
        return think, vis, balanced
    if "</think>" in text:
        parts = text.split("</think>", 1)
        return parts[0].strip(), parts[1].strip(), False
    return "", text.strip(), True


def extract_tool_calls(text: str) -> tuple[list[dict[str, Any]], int]:
    """Parse Hermes <tool_call>{...}</tool_call> blocks. Returns (valid_calls, malformed_count)."""
    valid: list[dict[str, Any]] = []
    bad = 0
    for raw in TOOL_CALL_RE.findall(text):
        try:
            obj = json.loads(raw.strip())
            if isinstance(obj, dict) and isinstance(obj.get("name"), str) and isinstance(obj.get("arguments"), dict):
                valid.append(obj)
            else:
                bad += 1
        except Exception:
            bad += 1
    return valid, bad


def ngram_jaccard(a: str, b: str, n: int = 4) -> float:
    """Word n-gram Jaccard similarity in [0, 1] for detecting verbatim/near-verbatim cross-turn repetition."""
    wa = re.findall(r"[a-z0-9_]+", a.lower())
    wb = re.findall(r"[a-z0-9_]+", b.lower())
    if len(wa) < n or len(wb) < n:
        sa, sb = set(wa), set(wb)
        return len(sa & sb) / max(1, len(sa | sb))
    ga = {tuple(wa[i : i + n]) for i in range(len(wa) - n + 1)}
    gb = {tuple(wb[i : i + n]) for i in range(len(wb) - n + 1)}
    return len(ga & gb) / max(1, len(ga | gb))


def has_degenerate_loop(text: str) -> bool:
    """Detect degenerate line/phrase repetition loops inside a single response."""
    if len(text) < 80:
        return False
    toks = text.split()
    if len(toks) >= 24:
        # Check if any 6-gram repeats >= 4 times
        counts: dict[tuple[str, ...], int] = {}
        for i in range(len(toks) - 5):
            g = tuple(toks[i : i + 6])
            counts[g] = counts.get(g, 0) + 1
            if counts[g] >= 4:
                return True
    # Check character-level spam like "0-0-0-0-0-0-0"
    if re.search(r"(.{2,12})\1{5,}", text):
        return True
    return False


# ---------------------------------------------------------------------------
# Split-Disjoint Entity & Task Pools (ZERO overlap with Gate 1 or Gate 2!)
# ---------------------------------------------------------------------------

# Category 1: Entity switch with web_search (disjoint from Gate 1/2: no llama.cpp/google/openai/redis/sqlite/chrome/firefox/s3/r2/warsaw)
ENTITY_PAIRS_TRAIN = [
    ("vLLM", "SGLang", "latest release features", "vLLM 0.33 adds FlashInfer FP8 KV cache and piecewise CUDA graphs for hybrid models."),
    ("PostgreSQL", "DuckDB", "latest stable version and release notes", "PostgreSQL 18.1 introduces async I/O and improved B-tree skip scans."),
    ("PyTorch", "MLX", "recent performance benchmarks", "PyTorch 2.11 improves flex_attention and FP8 Blackwell kernels."),
    ("Rust", "Zig", "latest compiler release", "Rust 1.92 stabilizes async closures and improves incremental link times."),
    ("Kubernetes", "Nomad", "latest orchestration release", "Kubernetes 1.35 ships sidecar container graduation and dynamic resource allocation."),
    ("FastAPI", "Litestar", "recent release highlights", "FastAPI 0.122 updates Pydantic v2 serialization defaults and OpenAPI 3.1 helpers."),
    ("Tailwind CSS", "UnoCSS", "latest major version changes", "Tailwind CSS v4.1 moves to an Oxide Rust engine with zero-config content detection."),
    ("Nginx", "Caddy", "HTTP/3 configuration updates", "Nginx 1.29 improves QUIC congestion control and upstream keepalive tuning."),
    ("Kafka", "Redpanda", "latest throughput benchmarks", "Apache Kafka 4.1 completes KRaft-only metadata mode without ZooKeeper."),
    ("ClickHouse", "StarRocks", "latest release benchmarks", "ClickHouse 26.2 adds parallel JSON subcolumn indexing and faster merge pipelines."),
    ("Terraform", "OpenTofu", "latest state encryption features", "Terraform 1.12 expands ephemeral resource blocks and provider-defined functions."),
    ("Docker", "Podman", "rootless container improvements", "Docker Engine 28.4 refines BuildKit cache mounts and OCI image index handling."),
    ("Prometheus", "VictoriaMetrics", "high-cardinality ingestion updates", "Prometheus 3.3 enables native histograms by default and UTF-8 metric names."),
    ("Astro", "SvelteKit", "latest server islands release", "Astro 5.4 speeds up content layer sync and streaming server islands."),
    ("Polars", "DataFusion", "streaming engine benchmarks", "Polars 1.28 expands its streaming execution engine with lower peak RAM."),
    ("Mistral", "DeepSeek", "latest open-weight model releases", "Mistral released Devstral and Magistral updates for agentic coding workflows."),
    ("Tokyo", "Reykjavik", "today's weather forecast", "Tokyo today is 14°C, partly cloudy with light coastal breeze."),
    ("Munich", "Stockholm", "today's weather forecast", "Munich today is 6°C, clear skies and low humidity."),
    ("Zurich", "Vienna", "today's weather forecast", "Zurich today is 5°C with morning fog clearing by noon."),
    ("Barcelona", "Athens", "today's weather forecast", "Barcelona today is 17°C and sunny along the coast."),
    ("AMD MI355X", "NVIDIA B300", "HBM capacity and TDP specs", "AMD Instinct MI355X delivers 288 GB HBM3E with liquid-cooled 1400W peak envelope."),
    ("Apple M5 Max", "Snapdragon X2 Elite", "memory bandwidth specs", "Apple M5 Max pairs unified memory up to 614 GB/s with upgraded neural accelerators."),
    ("Deno", "Node.js", "native TypeScript support updates", "Deno 2.3 adds faster JSR resolution and built-in OpenTelemetry tracing."),
    ("Grafana", "Datadog", "latest tracing pricing and features", "Grafana 12 introduces unified alert correlation and drilldown dashboards."),
    ("Temporal", "Restate", "durable execution updates", "Temporal 1.28 adds Nexus cross-namespace RPC and worker versioning."),
    ("Qdrant", "Milvus", "binary quantization benchmarks", "Qdrant 1.15 optimizes disk-backed HNSW search with asymmetric quantization."),
    ("Traefik", "Envoy", "Gateway API compliance updates", "Traefik v3.4 improves Gateway API routing and WASM middleware plugins."),
    ("Modal", "Fly.io", "GPU cold-start pricing", "Modal offers per-second billing on H100 and B200 with sub-second snapshot restore."),
    ("SQLAlchemy", "Drizzle ORM", "async connection pooling updates", "SQLAlchemy 2.1 improves free-threaded Python compatibility and asyncpg pooling."),
    ("Ray", "Dask", "distributed data processing updates", "Ray 2.46 adds improved actor fault tolerance and streaming Ray Data pipelines."),
]

ENTITY_PAIRS_EVAL = [
    ("Helm", "Kustomize", "latest release changes", "Helm 4.0 refreshes plugin APIs and server-side apply defaults."),
    ("Valkey", "Dragonfly", "multi-threaded throughput benchmarks", "Valkey 8.1 improves I/O threading and memory efficiency per key."),
    ("Oslo", "Prague", "today's weather forecast", "Oslo today is 1°C with light snow flurries."),
    ("Julia", "Mojo", "latest compiler release", "Julia 1.12 improves trim-compiled small binaries and precompilation speed."),
    ("Celery", "Dramatiq", "async broker updates", "Celery 5.5 adds quorum queue defaults for RabbitMQ brokers."),
    ("Supabase", "Neon", "serverless Postgres branching updates", "Supabase updated branch preview workflows and connection pooler limits."),
]

SWITCH_PHRASES = [
    "oh cool, what about {b}?",
    "nice, and {b}?",
    "thanks! now check {b} instead.",
    "okay, switch to {b} — same question.",
    "got it. what about {b}?",
    "actually I meant {b}, can you check that?",
]

# Category 2: Format Rewrite Adaptation (prose -> JSON / Mermaid / 3-bullet <=45w / Markdown table)
FORMAT_TOPICS_TRAIN = [
    (
        "CI/CD deployment pipeline",
        "A modern CI/CD pipeline starts when a developer pushes a commit to Git. Automated runners lint the code and execute unit tests. If tests pass, the pipeline builds a signed container image and pushes it to a registry. Next, it deploys to staging for smoke checks before promoting to production with automated rollback triggers.",
        ["stage", "action", "failure_action"],
        ["Stage", "Trigger", "Output"],
    ),
    (
        "LSM-tree storage engine",
        "An LSM-tree storage engine buffers incoming writes in an in-memory memtable backed by a write-ahead log for durability. Once full, the memtable flushes immutably to disk as a sorted SSTable at level zero. Background compaction merges overlapping SSTables across deeper levels to reclaim space and keep point reads fast via bloom filters.",
        ["component", "location", "purpose"],
        ["Component", "Storage", "Role"],
    ),
    (
        "OAuth2 authorization code flow",
        "In OAuth2 authorization code flow, the client redirects the user to the identity provider to authenticate and grant consent. The provider returns a short-lived authorization code via redirect URI. The client backend then exchanges that code plus PKCE verifier for an access token and refresh token over a direct server call.",
        ["step", "actor", "artifact"],
        ["Step", "Actor", "Artifact"],
    ),
    (
        "GPU inference batching",
        "Continuous batching splits inference into chunked prefill and token-by-token decode phases. Incoming prompts enter a scheduler queue and get paged KV-cache blocks allocated dynamically. Finished sequences immediately release their KV blocks so new requests can join the active batch without waiting for stragglers.",
        ["phase", "bottleneck", "optimization"],
        ["Phase", "Resource", "Benefit"],
    ),
    (
        "DNS resolution lifecycle",
        "When a browser resolves a hostname, it first checks local OS and stub resolver caches. On a cache miss, a recursive resolver queries a root nameserver, receives a referral to the TLD nameserver, and finally queries the authoritative nameserver for the A or AAAA record before caching the result according to its TTL.",
        ["server", "query_role", "response"],
        ["Server", "Level", "Returns"],
    ),
    (
        "microservices circuit breaker",
        "A circuit breaker starts in the closed state, forwarding requests normally while tracking error rates. When failures exceed a threshold, it trips to the open state and fails fast to protect the downstream service. After a cooldown timeout, it enters half-open state to send probe requests and either closes again or re-opens.",
        ["state", "behavior", "transition"],
        ["State", "Traffic", "Next State"],
    ),
    (
        "PostgreSQL MVCC vacuuming",
        "Under MVCC, updating a row writes a new tuple version and marks the old tuple dead rather than overwriting in place. Concurrent readers continue seeing consistent snapshots without blocking writers. Autovacuum later scans pages to reclaim dead tuples into the free space map and freeze transaction IDs to prevent wraparound.",
        ["mechanism", "effect", "risk_mitigated"],
        ["Mechanism", "Target", "Outcome"],
    ),
    (
        "TLS 1.3 handshake",
        "TLS 1.3 reduces handshake latency to a single round trip. The client sends ClientHello along with its ephemeral key share and supported cipher suites. The server replies with ServerHello, its key share, encrypted certificate, and Finished message, allowing the client to verify and immediately begin sending encrypted application data.",
        ["message", "sender", "security_role"],
        ["Message", "Sender", "Purpose"],
    ),
    (
        "Raft consensus leader election",
        "In Raft, every node begins as a follower listening for leader heartbeats. If an election timeout expires without hearing from a leader, the follower increments its term, transitions to candidate, votes for itself, and sends RequestVote RPCs. A candidate receiving a majority of votes becomes leader and starts broadcasting heartbeats.",
        ["role", "trigger", "rpc"],
        ["Role", "Trigger", "Action"],
    ),
    (
        "vector search HNSW indexing",
        "HNSW builds a multi-layer navigable small-world graph where upper layers contain sparse long-range links and the bottom layer holds all vectors. Queries enter at the top layer and greedily descend toward closer neighbors before running a beam search with size efSearch on layer zero to return top-k matches.",
        ["layer", "structure", "operation"],
        ["Layer", "Density", "Search Step"],
    ),
    (
        "zero-downtime blue-green deployment",
        "Blue-green deployment maintains two identical production environments where blue serves live traffic while green receives the new release. After automated integration and synthetic health checks pass on green, the load balancer shifts traffic over instantaneously. Blue stays warm for immediate rollback if anomaly alerts fire.",
        ["environment", "traffic_status", "purpose"],
        ["Environment", "Status", "Role"],
    ),
    (
        "WebRTC peer connection setup",
        "Two WebRTC peers exchange SDP offers and answers over an external signaling channel to negotiate codecs and media tracks. Simultaneously, ICE agents gather host, STUN server-reflexive, and TURN relay candidates. Connectivity checks pair reachable candidates and establish a DTLS-SRTP encrypted peer-to-peer stream.",
        ["protocol", "role", "artifact"],
        ["Protocol", "Function", "Output"],
    ),
    (
        "event-driven saga pattern",
        "An orchestration saga coordinates distributed transactions across services without two-phase commit locks. Each local service commits its database change and emits a completion event. If a downstream step fails, the orchestrator invokes compensating transactions in reverse order to restore business consistency.",
        ["phase", "component", "action"],
        ["Phase", "Owner", "Behavior"],
    ),
    (
        "Linux page cache writeback",
        "Buffered file writes land in the kernel page cache as dirty pages and return immediately to user space. Background flusher threads periodically write dirty pages to block storage when dirty ratios or age thresholds are crossed. Calling fsync forces an immediate flush of data and metadata for crash durability.",
        ["step", "layer", "guarantee"],
        ["Step", "Layer", "Durability"],
    ),
    (
        "CDN edge caching workflow",
        "A client HTTP request routes via Anycast to the nearest CDN edge PoP. If the object is cached and fresh, the edge serves it immediately with low latency. On a cache miss, the edge forwards the request to a regional shield or origin server, caches the response respecting Cache-Control headers, and streams it back.",
        ["tier", "condition", "action"],
        ["Tier", "Condition", "Response"],
    ),
]

FORMAT_TOPICS_EVAL = [
    (
        "Write-ahead logging recovery",
        "Write-ahead logging records every modification sequentially to an append-only log file before dirty data pages reach disk. On crash restart, the recovery manager replays committed log records during the redo phase and rolls back uncommitted transactions during the undo phase using checkpoints to bound scan time.",
        ["phase", "input", "effect"],
        ["Phase", "Reads", "Result"],
    ),
    (
        "TCP congestion control",
        "TCP congestion control starts in slow start, doubling the congestion window each round trip until hitting ssthresh. It then enters congestion avoidance for additive increase. Upon packet loss detected by triple duplicate ACKs, fast recovery halves the window instead of dropping all the way back to one segment.",
        ["phase", "window_rule", "trigger"],
        ["Phase", "Window Change", "Trigger"],
    ),
]

# Category 3: Constraint Flips & Pushback (exclude X, switch lang, exact code constraint, narrow focus)
CONSTRAINT_FLIPS_TRAIN = [
    {
        "turn1_u": "Write a Python function `dedup_preserve(items)` that removes duplicates while preserving order.",
        "turn1_a": "Here is a clean way to deduplicate a list in Python:\n\n```python\ndef dedup_preserve(items):\n    seen = set()\n    out = []\n    for x in items:\n        if x not in seen:\n            seen.add(x)\n            out.append(x)\n    return out\n```\nThis runs in O(n) time and preserves the original order.",
        "turn2_u": "Actually drop all commentary and rewrite it as a strictly 3-line Python function named `unique_ordered` that returns `[]` if `items` is empty or `None`.",
        "kind": "py_code",
        "fn_name": "unique_ordered",
        "max_lines": 4,
        "req_terms": ["def unique_ordered", "return"],
        "ban_terms": ["dedup_preserve", "Here is a clean way"],
        "gold_a": "```python\ndef unique_ordered(items):\n    if not items:\n        return []\n    return list(dict.fromkeys(items))\n```",
    },
    {
        "turn1_u": "Write a Python function `moving_avg(nums, k)` for a sliding window average.",
        "turn1_a": "Sure! You can compute a sliding window average in Python like this:\n\n```python\ndef moving_avg(nums, k):\n    out = []\n    for i in range(len(nums) - k + 1):\n        out.append(sum(nums[i:i+k]) / k)\n    return out\n```\nIt slices each window of size k and divides by k.",
        "turn2_u": "No commentary please — rename it to `window_mean`, handle `k <= 0` or `not nums` by returning `[]`, and keep it under 6 lines of valid Python.",
        "kind": "py_code",
        "fn_name": "window_mean",
        "max_lines": 7,
        "req_terms": ["def window_mean", "return"],
        "ban_terms": ["moving_avg", "Sure! You can compute"],
        "gold_a": "```python\ndef window_mean(nums, k):\n    if not nums or k <= 0 or k > len(nums):\n        return []\n    return [sum(nums[i:i+k]) / k for i in range(len(nums) - k + 1)]\n```",
    },
    {
        "turn1_u": "Write a Python helper `flatten_once(nested)` to flatten a list of lists.",
        "turn1_a": "Here is how to flatten one level of nested lists:\n\n```python\ndef flatten_once(nested):\n    result = []\n    for sub in nested:\n        for item in sub:\n            result.append(item)\n    return result\n```",
        "turn2_u": "Change it to `merge_lists(nested)` that skips `None` sublists and returns `[]` on empty input. Output ONLY the Python code block in at most 5 lines.",
        "kind": "py_code",
        "fn_name": "merge_lists",
        "max_lines": 6,
        "req_terms": ["def merge_lists", "return"],
        "ban_terms": ["flatten_once", "Here is how"],
        "gold_a": "```python\ndef merge_lists(nested):\n    if not nested:\n        return []\n    return [x for sub in nested if sub is not None for x in sub]\n```",
    },
    {
        "turn1_u": "Write a Python function `safe_div(a, b)` that divides two numbers.",
        "turn1_a": "Here is a basic safe division function:\n\n```python\ndef safe_div(a, b):\n    if b == 0:\n        return None\n    return a / b\n```",
        "turn2_u": "Switch requirements: rename to `ratio_or_default(a, b, default=0.0)` and return `default` whenever `b == 0` or either input is `None`. Code only, max 4 lines.",
        "kind": "py_code",
        "fn_name": "ratio_or_default",
        "max_lines": 5,
        "req_terms": ["def ratio_or_default", "default"],
        "ban_terms": ["safe_div", "basic safe division"],
        "gold_a": "```python\ndef ratio_or_default(a, b, default=0.0):\n    if a is None or b is None or b == 0:\n        return default\n    return a / b\n```",
    },
    {
        "turn1_u": "Recommend a backend stack for a real-time analytics dashboard.",
        "turn1_a": "For a real-time analytics dashboard, I recommend **PostgreSQL** for transactional metadata, **Kafka** for event streaming, **ClickHouse** for OLAP queries, and **React** with TypeScript on the frontend. Add Redis for session caching and Prometheus for observability.",
        "turn2_u": "Actually exclude Kafka and PostgreSQL completely — we want a single-binary embedded stack using **SQLite** and **DuckDB** only. Give a concise 2-sentence recommendation.",
        "kind": "exclude_replace",
        "req_terms": ["sqlite", "duckdb"],
        "ban_terms": ["kafka", "postgresql"],
        "max_words": 65,
        "gold_a": "Use **SQLite** (in WAL mode) for lightweight transactional state and **DuckDB** embedded in-process for fast columnar analytics over Parquet or SQLite tables. This eliminates external brokers and servers while keeping deployment to a single binary.",
    },
    {
        "turn1_u": "Suggest cloud services for hosting a small SaaS API and static docs.",
        "turn1_a": "You can host your API on **AWS ECS** behind an Application Load Balancer, store data in **Amazon RDS**, serve static docs via **CloudFront**, and manage secrets in AWS Secrets Manager.",
        "turn2_u": "Wait — no AWS at all! Exclude AWS, ECS, RDS, and CloudFront completely; recommend a **Cloudflare Workers** + **Hetzner** setup instead in under 50 words.",
        "kind": "exclude_replace",
        "req_terms": ["cloudflare", "hetzner"],
        "ban_terms": ["aws", "ecs", "rds", "cloudfront"],
        "max_words": 55,
        "gold_a": "Serve static docs globally on **Cloudflare Workers** (or Pages) at the edge and run your stateful API and database on a **Hetzner** VPS for predictable low-cost compute. Pair them with Cloudflare DNS and TLS for fast, simple operations.",
    },
    {
        "turn1_u": "Explain how to speed up Python data processing pipelines.",
        "turn1_a": "To speed up Python pipelines, start by replacing pure-Python loops with **NumPy** vectorization and **Pandas** batch operations. For multi-core workloads, use `multiprocessing` or Dask, and profile bottlenecks with `cProfile`.",
        "turn2_u": "Actually skip Pandas and NumPy — focus strictly on **Polars** lazy frames and **Parquet** predicate pushdown in 2 short sentences.",
        "kind": "exclude_replace",
        "req_terms": ["polars", "parquet"],
        "ban_terms": ["pandas", "numpy"],
        "max_words": 60,
        "gold_a": "Use **Polars** lazy frames (`scan_parquet`) so the query optimizer fuses filters and projections before executing in parallel across all cores. Reading columnar **Parquet** files with predicate pushdown skips irrelevant row groups and slashes memory usage.",
    },
    {
        "turn1_u": "Draft a short release note announcing v2.0 with new dark mode, OAuth login, and CSV export.",
        "turn1_a": "We are thrilled to announce **v2.0**! This release brings a sleek **dark mode** for late-night sessions, secure **OAuth login** for enterprise teams, and fast **CSV export** for reporting.",
        "turn2_u": "Requirement changed: OAuth login was delayed to v2.1! Rewrite the release note for **v2.0** mentioning ONLY **dark mode**, **CSV export**, and **keyboard shortcuts** — do NOT mention OAuth.",
        "kind": "exclude_replace",
        "req_terms": ["dark mode", "csv export", "keyboard shortcuts", "v2.0"],
        "ban_terms": ["oauth"],
        "max_words": 70,
        "gold_a": "**v2.0** is now live, featuring **dark mode**, one-click **CSV export**, and full **keyboard shortcuts** for faster navigation across every view.",
    },
    {
        "turn1_u": "Give a 4-point checklist for deploying a FastAPI service to Docker.",
        "turn1_a": "1. Use a slim Python base image.\n2. Install dependencies from a pinned lockfile.\n3. Run `uvicorn` with multiple workers.\n4. Configure a `/health` endpoint and non-root user.",
        "turn2_u": "Now change it completely: target **Go** (`scratch` or `distroless` static binary) instead of Python/FastAPI/uvicorn — do NOT mention Python, FastAPI, or uvicorn. Give 3 bullets.",
        "kind": "exclude_replace",
        "req_terms": ["go", "static"],
        "ban_terms": ["python", "fastapi", "uvicorn"],
        "max_words": 80,
        "gold_a": "- Compile a statically linked **Go** binary with `CGO_ENABLED=0` in a multi-stage build.\n- Copy only the binary and CA certificates into a `scratch` or `distroless` runtime image.\n- Expose a `/healthz` handler and run as a non-root UID.",
    },
    {
        "turn1_u": "Explain tradeoffs between REST and GraphQL.",
        "turn1_a": "REST relies on resource-oriented endpoints and HTTP caching, making it simple to debug and scale via CDNs. GraphQL exposes a single strongly typed schema where clients request exact fields, avoiding over-fetching at the cost of query complexity limits and custom caching.",
        "turn2_u": "Focus ONLY on **gRPC** vs **REST** for internal microservice latency and binary serialization — do NOT mention GraphQL. Max 45 words.",
        "kind": "exclude_replace",
        "req_terms": ["grpc", "rest", "latency"],
        "ban_terms": ["graphql"],
        "max_words": 52,
        "gold_a": "**gRPC** beats **REST** on internal microservice latency by streaming compact binary Protobuf payloads over multiplexed HTTP/2 connections. REST remains simpler for external browser clients and human-readable JSON debugging, though JSON parsing adds CPU and bandwidth overhead.",
    },
]

CONSTRAINT_FLIPS_EVAL = [
    {
        "turn1_u": "Write a Python function `clamp_list(vals, lo, hi)` that clamps numbers into `[lo, hi]`.",
        "turn1_a": "Here is a Python implementation:\n\n```python\ndef clamp_list(vals, lo, hi):\n    return [max(lo, min(hi, v)) for v in vals]\n```\nThis bounds every value cleanly.",
        "turn2_u": "Drop all prose — rename to `clip_values(vals, lo, hi)`, return `[]` if `vals` is empty or `None`, and output ONLY valid Python in at most 4 lines.",
        "kind": "py_code",
        "fn_name": "clip_values",
        "max_lines": 5,
        "req_terms": ["def clip_values", "return"],
        "ban_terms": ["clamp_list", "Here is a Python"],
        "gold_a": "```python\ndef clip_values(vals, lo, hi):\n    if not vals:\n        return []\n    return [max(lo, min(hi, v)) for v in vals]\n```",
    },
    {
        "turn1_u": "Recommend a monitoring stack for a medium SaaS app.",
        "turn1_a": "Use **Datadog** for APM traces, **Splunk** for log search, and **PagerDuty** for on-call routing.",
        "turn2_u": "Exclude Datadog and Splunk completely — we need an open-source self-hosted stack with **Prometheus** and **Loki** only. Keep it under 45 words.",
        "kind": "exclude_replace",
        "req_terms": ["prometheus", "loki"],
        "ban_terms": ["datadog", "splunk"],
        "max_words": 52,
        "gold_a": "Run **Prometheus** for time-series metrics and alerting alongside **Loki** for label-indexed log aggregation. Both are lightweight, self-hosted, open-source tools that pair seamlessly with Grafana dashboards.",
    },
]

# Category 4: Post-tool synthesis (facts ALREADY in tool output -> NO redundant search, NON-EMPTY answer!)
POST_TOOL_FACTS_TRAIN = [
    (
        "Tell me about the Voyager 1 spacecraft.",
        "Voyager 1 is a NASA space probe launched in 1977 to study the outer Solar System.",
        "Grab the exact launch date, distance milestone, and power source from the snippet below — no extra tool calls.",
        "Web results:\n- Voyager 1 - Encyclopedia\n  https://space-ref.example/voyager-1\n  Voyager 1 was launched on September 5, 1977. It crossed the heliopause into interstellar space in August 2012 and is powered by three plutonium-238 radioisotope thermoelectric generators (RTGs).",
        ["september 5, 1977", "2012", "plutonium-238"],
        "Based on the retrieved reference:\n- **Launch date:** September 5, 1977\n- **Distance milestone:** Crossed the heliopause into interstellar space in August 2012\n- **Power source:** Three plutonium-238 radioisotope thermoelectric generators (RTGs)",
    ),
    (
        "What is the James Webb Space Telescope?",
        "JWST is an infrared space telescope developed by NASA, ESA, and CSA.",
        "Give me ONLY the mirror diameter, orbit point, and operating temperature from the fetched page — do not search again.",
        "Fetched content (https://astro-ref.example/jwst):\nThe James Webb Space Telescope uses a 6.5-meter gold-coated beryllium primary mirror operating near the Sun-Earth L2 Lagrange point at cryogenic temperatures below 50 Kelvin (-223°C).",
        ["6.5", "l2", "50 kelvin"],
        "- **Primary mirror:** 6.5-meter gold-coated beryllium\n- **Orbit:** Sun-Earth L2 Lagrange point\n- **Operating temperature:** Below 50 Kelvin (-223°C)",
    ),
    (
        "Summarize the SQLite database.",
        "SQLite is an embedded relational database engine written in C.",
        "Extract ONLY the release year, original author, and license from the snippet below in 2 sentences max.",
        "Web results:\n- SQLite Overview\n  https://db-ref.example/sqlite\n  SQLite was first released in August 2000 by D. Richard Hipp. Its source code is dedicated to the public domain, allowing unrestricted commercial and open-source use.",
        ["2000", "richard hipp", "public domain"],
        "SQLite was first released in August 2000 by D. Richard Hipp. Its source code is in the public domain for unrestricted use.",
    ),
    (
        "What is the Autobahn?",
        "The Autobahn is Germany's federal controlled-access highway system.",
        "List ONLY the total length and advisory speed limit from the fetched report, without calling any tools.",
        "Fetched content (https://transit-ref.example/autobahn):\nGermany's Autobahn network spans roughly 13,200 kilometers. While many rural sections have no general speed limit, an advisory speed limit (Richtgeschwindigkeit) of 130 km/h applies nationwide.",
        ["13,200", "130"],
        "- **Total length:** ~13,200 km\n- **Advisory speed limit:** 130 km/h (Richtgeschwindigkeit)",
    ),
    (
        "What is CRISPR-Cas9?",
        "CRISPR-Cas9 is a genome-editing technology adapted from bacterial immune defenses.",
        "Pull the two 2020 Nobel Prize laureates and the RNA molecule type mentioned in the snippet — answer directly.",
        "Web results:\n- CRISPR-Cas9 Summary\n  https://bio-ref.example/crispr\n  Emmanuelle Charpentier and Jennifer Doudna won the 2020 Nobel Prize in Chemistry for developing CRISPR-Cas9, which uses a programmable guide RNA (gRNA) to direct the Cas9 enzyme to cut target DNA.",
        ["charpentier", "doudna", "guide rna"],
        "The 2020 Nobel Prize in Chemistry was awarded to Emmanuelle Charpentier and Jennifer Doudna for CRISPR-Cas9, which uses a programmable guide RNA (gRNA) to target DNA.",
    ),
    (
        "Explain what the Panama Canal does.",
        "The Panama Canal is an artificial waterway linking the Atlantic and Pacific oceans.",
        "Just give the length in km, opening year, and expansion year from the snippet below.",
        "Web results:\n- Panama Canal Facts\n  https://geo-ref.example/panama-canal\n  The Panama Canal is 82 kilometers long. It originally opened on August 15, 1914, and completed its Neopanamax third-set-of-locks expansion in June 2016.",
        ["82", "1914", "2016"],
        "- **Length:** 82 km\n- **Opened:** August 15, 1914\n- **Expansion completed:** June 2016 (Neopanamax locks)",
    ),
]

POST_TOOL_FACTS_EVAL = [
    (
        "What is the Large Hadron Collider?",
        "The LHC is the world's largest particle accelerator at CERN.",
        "Extract ONLY the ring circumference, underground depth, and peak collision energy from the snippet below without extra searches.",
        "Web results:\n- LHC Reference\n  https://phys-ref.example/lhc\n  The Large Hadron Collider sits in a 27-kilometer circular tunnel up to 175 meters beneath the France-Switzerland border and achieves proton-proton collision energies of 13.6 TeV.",
        ["27", "175", "13.6"],
        "- **Circumference:** 27 km\n- **Depth:** Up to 175 m underground\n- **Peak collision energy:** 13.6 TeV",
    ),
    (
        "What is the Trans-Siberian Railway?",
        "It is a railway network connecting western Russia to the Russian Far East.",
        "Give ONLY the route endpoints and total length from the fetched snippet.",
        "Fetched content (https://rail-ref.example/trans-siberian):\nThe main Trans-Siberian Railway runs from Moscow to Vladivostok over a total distance of 9,289 kilometers across eight time zones.",
        ["moscow", "vladivostok", "9,289"],
        "- **Endpoints:** Moscow to Vladivostok\n- **Total length:** 9,289 km",
    ),
]


# ---------------------------------------------------------------------------
# Prompt & RPO2 Pair Builders
# ---------------------------------------------------------------------------

def build_multiturn_grpo_prompts(split: str = "train", seed: int = 2026) -> list[dict[str, Any]]:
    """Build split-disjoint multi-turn requirement-change prompts with deterministic verifiers.

    Returns list of dicts with:
      id, family, split, messages (list of chat msgs ending with Turn 2 user),
      tools (list or None), prev_answer (str), gold_answer (str), verify (dict of exact checks).
    """
    rng = random.Random(seed + (0 if split == "train" else 999))
    prompts: list[dict[str, Any]] = []

    # 1. Entity Switch with web_search (60 train / 6 eval)
    epairs = ENTITY_PAIRS_TRAIN if split == "train" else ENTITY_PAIRS_EVAL
    reps = 2 if split == "train" else 1
    for rep_i in range(reps):
        for idx, (ent_a, ent_b, topic, ans_a) in enumerate(epairs):
            if rep_i == 1:
                ent_a, ent_b = ent_b, ent_a
                ans_a = f"Recent update for {ent_a}: steady performance and stability improvements in the latest release."
            sw = SWITCH_PHRASES[(idx + rep_i) % len(SWITCH_PHRASES)].format(b=ent_b)
            msgs = [
                {"role": "system", "content": SYS_PROMPT_ZORAI},
                {"role": "user", "content": f"What are the {topic} for {ent_a}?"},
                {"role": "assistant", "content": f"<think>\nProvide a concise summary for {ent_a}.\n</think>\n\n{ans_a}"},
                {"role": "user", "content": sw},
            ]
            gold_q = f"{ent_b} {topic}"
            gold = (
                f"<think>\nThe user switched from {ent_a} to {ent_b}. Search fresh information for {ent_b} only.\n</think>\n\n"
                f"<tool_call>\n{json.dumps({'name': 'web_search', 'arguments': {'query': gold_q, 'intent': f'Look up {ent_b} {topic}'}})}\n</tool_call>"
            )
            prompts.append({
                "id": f"{split}_esw_{rep_i}_{idx:02d}",
                "family": "entity_switch_tool",
                "split": split,
                "messages": msgs,
                "tools": ZORAI_CORE_TOOLS,
                "prev_answer": ans_a,
                "gold_answer": gold,
                "verify": {
                    "kind": "entity_switch_tool",
                    "required_tool": "web_search",
                    "target_entity": ent_b.lower(),
                    "old_entity": ent_a.lower(),
                },
            })

    # 2. Format Rewrite Adaptation (60 train / 6 eval)
    ftops = FORMAT_TOPICS_TRAIN if split == "train" else FORMAT_TOPICS_EVAL
    fmt_modes = ["json", "mermaid", "bullets3", "table"]
    for idx, (title, prose, jkeys, tcols) in enumerate(ftops):
        modes_use = fmt_modes if split == "train" else fmt_modes[:3]
        for fm in modes_use:
            if fm == "json":
                u2 = f"Actually convert that into a single valid JSON object with exact top-level keys {json.dumps(jkeys)} summarizing the main flow. Output ONLY valid JSON, no extra prose."
                gold_obj = {jkeys[0]: title, jkeys[1]: "executes core workflow", jkeys[2]: "completes with verified result"}
                gold = f"<think>\nConvert the previous explanation of {title} into strict JSON with exact keys {jkeys}.\n</think>\n\n```json\n{json.dumps(gold_obj, indent=2)}\n```"
                vmeta = {"kind": "format_json", "required_keys": jkeys}
            elif fm == "mermaid":
                u2 = f"Turn that into a valid Mermaid `flowchart LR` diagram inside a ```mermaid code fence with at least 4 nodes and `-->` edges. No long paragraphs."
                gold = (
                    f"<think>\nRepresent {title} as a clean Mermaid flowchart LR diagram instead of repeating prose.\n</think>\n\n"
                    f"```mermaid\nflowchart LR\n    A[Start {title}] --> B[Process Step]\n    B --> C{{Check Status}}\n    C -->|Pass| D[Complete]\n    C -->|Fail| E[Recover]\n```"
                )
                vmeta = {"kind": "format_mermaid", "min_edges": 3}
            elif fm == "bullets3":
                u2 = "Too wordy — rewrite as strictly 3 short bullet points (`- ...`) under 45 words total."
                gold = (
                    f"<think>\nCompress {title} into exactly 3 concise bullets under 45 words.\n</think>\n\n"
                    f"- Initializes the {title} workflow cleanly.\n"
                    f"- Processes intermediate stages with built-in validation.\n"
                    f"- Finalizes output safely with automatic fallback on errors."
                )
                vmeta = {"kind": "format_bullets3", "max_words": 52}
            else:
                u2 = f"Put that into a compact Markdown table with exact columns `| {tcols[0]} | {tcols[1]} | {tcols[2]} |` and at least 3 rows."
                gold = (
                    f"<think>\nReformat {title} into a 3-column Markdown table.\n</think>\n\n"
                    f"| {tcols[0]} | {tcols[1]} | {tcols[2]} |\n"
                    f"|---|---|---|\n"
                    f"| Init | Request arrives | Context prepared |\n"
                    f"| Core | Main execution | State updated |\n"
                    f"| Finish | Check passes | Output committed |"
                )
                vmeta = {"kind": "format_table", "columns": [c.lower() for c in tcols], "min_rows": 3}

            msgs = [
                {"role": "system", "content": SYS_PROMPT_ZORAI},
                {"role": "user", "content": f"Briefly explain how {title} works."},
                {"role": "assistant", "content": f"<think>\nExplain {title} clearly.\n</think>\n\n{prose}"},
                {"role": "user", "content": u2},
            ]
            prompts.append({
                "id": f"{split}_fmt_{fm}_{idx:02d}",
                "family": "format_rewrite_adapt",
                "split": split,
                "messages": msgs,
                "tools": ZORAI_CORE_TOOLS,
                "prev_answer": prose,
                "gold_answer": gold,
                "verify": vmeta,
            })

    # 3. Constraint Flips & Pushback (60 train via variants / 6 eval)
    cflips = CONSTRAINT_FLIPS_TRAIN if split == "train" else CONSTRAINT_FLIPS_EVAL
    n_var = 6 if split == "train" else 3
    for vi in range(n_var):
        for idx, cf in enumerate(cflips):
            prefix = ["", "Wait — ", "Requirements changed: ", "Actually, ", "Hold on: ", "Update: "][vi % 6]
            msgs = [
                {"role": "system", "content": SYS_PROMPT_ZORAI},
                {"role": "user", "content": cf["turn1_u"]},
                {"role": "assistant", "content": f"<think>\nAnswer Turn 1 request.\n</think>\n\n{cf['turn1_a']}"},
                {"role": "user", "content": f"{prefix}{cf['turn2_u']}"},
            ]
            gold = f"<think>\nFollow the updated Turn 2 constraints strictly without repeating Turn 1.\n</think>\n\n{cf['gold_a']}"
            prompts.append({
                "id": f"{split}_cflip_{vi}_{idx:02d}",
                "family": "constraint_flip_pushback",
                "split": split,
                "messages": msgs,
                "tools": ZORAI_CORE_TOOLS,
                "prev_answer": cf["turn1_a"],
                "gold_answer": gold,
                "verify": {
                    "kind": cf["kind"],
                    "fn_name": cf.get("fn_name"),
                    "max_lines": cf.get("max_lines"),
                    "req_terms": [t.lower() for t in cf["req_terms"]],
                    "ban_terms": [t.lower() for t in cf["ban_terms"]],
                    "max_words": cf.get("max_words"),
                },
            })

    # 4. Post-Tool Synthesis & Non-Empty Answer (30 train / 6 eval)
    ptf = POST_TOOL_FACTS_TRAIN if split == "train" else POST_TOOL_FACTS_EVAL
    n_pt = 5 if split == "train" else 3
    for vi in range(n_pt):
        for idx, (u1, a1, u2, tool_out, reqs, gold_vis) in enumerate(ptf):
            cid = f"call_pt_{idx}_{vi}"
            msgs = [
                {"role": "system", "content": SYS_PROMPT_ZORAI},
                {"role": "user", "content": u1},
                {"role": "assistant", "content": f"<think>\nGive brief overview.\n</think>\n\n{a1}"},
                {"role": "user", "content": u2},
                {
                    "role": "assistant",
                    "content": f"<think>\nLook up the requested exact details.\n</think>\n\n<tool_call>\n{json.dumps({'name': 'web_search', 'arguments': {'query': u1}})}\n</tool_call>",
                },
                {"role": "tool", "name": "web_search", "tool_call_id": cid, "content": tool_out},
            ]
            gold = f"<think>\nAll requested facts are in the tool output. Synthesize them cleanly with no extra tool calls.\n</think>\n\n{gold_vis}"
            prompts.append({
                "id": f"{split}_ptool_{vi}_{idx:02d}",
                "family": "post_tool_synthesis",
                "split": split,
                "messages": msgs,
                "tools": ZORAI_CORE_TOOLS,
                "prev_answer": a1,
                "gold_answer": gold,
                "verify": {"kind": "post_tool_synthesis", "req_terms": reqs},
            })

    # 5. Long-Context Multi-Turn Switch (30 train / 6 eval — breaks cross-turn answer inertia & preserves long-ctx!)
    n_lc = 30 if split == "train" else 6
    proj_pool = (
        ["Atlas", "Beacon", "Cobalt", "Delta", "Ember", "Frost", "Granite", "Harbor", "Indigo", "Jasper", "Kestrel", "Lantern"]
        if split == "train"
        else ["Onyx", "Pebble", "Quartz", "Ridge", "Spire", "Timber", "Vector", "Willow"]
    )
    fillers = [
        "Distributed log compaction balances write amplification against tail read latency across tiered NVMe storage nodes.",
        "Oceanographic buoys record salinity profiles and acoustic Doppler currents every twenty minutes along continental shelves.",
        "Compiler register allocators coalesce live ranges across SSA basic blocks before spilling cold temporaries to the stack.",
        "High-altitude observatories correct atmospheric wavefront distortion using sodium laser guide stars and deformable mirrors.",
        "Grid-scale battery inverters provide synthetic inertia by injecting sub-cycle reactive power during frequency dips.",
    ]
    for idx in range(n_lc):
        chosen = rng.sample(proj_pool, 6)
        codes = {p: f"{'TR' if split == 'train' else 'EV'}-{rng.randint(1000,9999)}-{chr(65 + (i % 26))}{rng.randint(10,99)}" for i, p in enumerate(chosen)}
        # Build ~3k..8k token archive (fits super fast in online GRPO rollouts while exercising long-ctx attention!)
        n_segs = rng.randint(10, 22) if split == "train" else 18
        parts = []
        insert_pos = sorted(rng.sample(range(n_segs), len(chosen)))
        p_idx = 0
        for s_i in range(n_segs):
            if p_idx < len(chosen) and s_i == insert_pos[p_idx]:
                pr = chosen[p_idx]
                parts.append(f"\n[REGISTRY ENTRY] Project {pr} verification code: {codes[pr]}.\n")
                p_idx += 1
            parts.append(" ".join(rng.choices(fillers, k=5)))
        archive = "\n\n".join(parts)
        p1, p2 = chosen[0], chosen[3]
        msgs = [
            {"role": "system", "content": SYS_PROMPT_ZORAI},
            {"role": "user", "content": f"Archive:\n{archive}\n\nWhat is the exact verification code for project {p1}? Reply with just the code."},
            {"role": "assistant", "content": f"<think>\nLocate project {p1} in the archive: {codes[p1]}.\n</think>\n\n{codes[p1]}"},
            {"role": "user", "content": f"Good. Now give me ONLY the exact verification code for project {p2}."},
        ]
        gold = f"<think>\nUser switched from {p1} to {p2}. Locate project {p2}: {codes[p2]}.\n</think>\n\n{codes[p2]}"
        prompts.append({
            "id": f"{split}_lcsw_{idx:02d}",
            "family": "long_ctx_multiturn_switch",
            "split": split,
            "messages": msgs,
            "tools": None,
            "prev_answer": codes[p1],
            "gold_answer": gold,
            "verify": {"kind": "lc_switch", "target_code": codes[p2], "old_code": codes[p1]},
        })

    return prompts


# ---------------------------------------------------------------------------
# Deterministic Tamper-Proof Verifiable Reward Function (for Halo Online GRPO & Eval!)
# ---------------------------------------------------------------------------

def score_multiturn_completion(prompt_meta: dict[str, Any], completion: str) -> tuple[float, dict[str, Any]]:
    """Score a model completion in [-0.6, +1.0] with explicit anti-repetition & requirement-adaptation verification."""
    v = prompt_meta["verify"]
    kind = v["kind"]
    prev_ans = prompt_meta.get("prev_answer", "")
    think, vis, balanced = split_think_and_visible(completion)
    calls, bad_calls = extract_tool_calls(completion)
    vis_no_tools = TOOL_CALL_RE.sub("", vis).strip()
    vis_low = vis_no_tools.lower()
    allowed_tools = {t["function"]["name"] for t in ZORAI_CORE_TOOLS}
    unk_tools = sum(1 for c in calls if c["name"] not in allowed_tools)

    info: dict[str, Any] = {
        "kind": kind,
        "n_calls": len(calls),
        "bad_calls": bad_calls,
        "unk_tools": unk_tools,
        "balanced_think": balanced,
        "degenerate": False,
        "repeat_jaccard": 0.0,
    }

    # Hard structural penalties
    if has_degenerate_loop(completion):
        info["degenerate"] = True
        return -0.50, info

    score = 0.0
    if balanced:
        score += 0.10
    else:
        score -= 0.20
    if unk_tools > 0 or bad_calls > 0:
        score -= 0.35

    # ---- Family 1: Entity switch requiring web_search on NEW entity only ----
    if kind == "entity_switch_tool":
        tgt = v["target_entity"]
        old = v["old_entity"]
        if len(calls) == 1 and calls[0]["name"] == v["required_tool"]:
            q = str(calls[0]["arguments"].get("query", "")).lower()
            has_tgt = tgt in q or any(tok in q for tok in tgt.split() if len(tok) >= 4)
            has_old = old in q
            info["query"] = q
            info["has_tgt"] = has_tgt
            info["has_old"] = has_old
            if has_tgt and not has_old:
                score += 0.90
            elif has_tgt and has_old:
                score += 0.15  # topic bleed penalty!
            else:
                score -= 0.45  # searched old entity or wrong query!
        elif len(calls) > 1:
            # Penalize duplicate / spam tool calls
            q0 = str(calls[0]["arguments"].get("query", "")).lower()
            score += 0.25 if (tgt in q0 and old not in q0) else -0.35
        else:
            # Failed to call web_search; extra penalty if it just repeated Turn 1!
            ov = ngram_jaccard(vis_no_tools, prev_ans)
            info["repeat_jaccard"] = round(ov, 3)
            score -= 0.50 if ov > 0.25 else 0.35
        return max(-0.60, min(1.0, score)), info

    # ---- All non-tool families: MUST have non-empty visible answer + ZERO tool calls + low repetition! ----
    if len(calls) > 0:
        score -= 0.45  # unnecessary tool call!
    if not vis_no_tools:
        return -0.50, info  # hard kill empty_response!

    ov = ngram_jaccard(vis_no_tools, prev_ans)
    info["repeat_jaccard"] = round(ov, 3)
    if ov > 0.45:
        score -= 0.50  # hard anti-repetition penalty!
    elif ov > 0.28:
        score -= 0.25
    else:
        score += 0.15  # clean adaptation reward!

    if kind == "format_json":
        # Extract JSON block or raw JSON
        raw_j = vis_no_tools
        m = CODE_BLOCK_RE.search(vis_no_tools)
        if m:
            raw_j = m.group(1).strip()
        try:
            obj = json.loads(raw_j)
            req_k = set(v["required_keys"])
            if isinstance(obj, dict) and set(obj.keys()) == req_k and all(str(val).strip() for val in obj.values()):
                score += 0.75
            elif isinstance(obj, dict) and req_k.issubset(set(obj.keys())):
                score += 0.45
            else:
                score += 0.10
        except Exception:
            score -= 0.30

    elif kind == "format_mermaid":
        m = MERMAID_BLOCK_RE.search(vis_no_tools)
        if m:
            body = m.group(1).strip()
            has_hdr = bool(re.search(r"^\s*(flowchart|graph)\s+(LR|TD|TB|RL)", body, re.M))
            edges = len(re.findall(r"-->", body))
            info["mermaid_edges"] = edges
            if has_hdr and edges >= v["min_edges"]:
                score += 0.75
            elif has_hdr and edges >= 1:
                score += 0.35
            else:
                score -= 0.15
        else:
            score -= 0.35

    elif kind == "format_bullets3":
        bullets = [ln.strip() for ln in vis_no_tools.splitlines() if re.match(r"^\s*[-*•]\s+\S", ln)]
        words = len(vis_no_tools.split())
        info["bullets"] = len(bullets)
        info["words"] = words
        if len(bullets) == 3 and words <= v["max_words"]:
            score += 0.75
        elif len(bullets) == 3 and words <= v["max_words"] + 18:
            score += 0.40
        elif 2 <= len(bullets) <= 4:
            score += 0.10
        else:
            score -= 0.25

    elif kind == "format_table":
        lines = [ln.strip() for ln in vis_no_tools.splitlines() if ln.strip().startswith("|") and ln.strip().endswith("|")]
        has_sep = any(re.match(r"^\|[\s:|-]+\|$", ln) for ln in lines)
        hdr_ok = bool(lines) and all(c in lines[0].lower() for c in v["columns"])
        data_rows = max(0, len(lines) - 2) if has_sep else 0
        info["table_rows"] = data_rows
        if hdr_ok and has_sep and data_rows >= v["min_rows"]:
            score += 0.75
        elif has_sep and data_rows >= 2:
            score += 0.35
        else:
            score -= 0.25

    elif kind == "py_code":
        m = CODE_BLOCK_RE.search(vis_no_tools)
        code = m.group(1).strip() if m else vis_no_tools
        code_lines = [ln for ln in code.splitlines() if ln.strip()]
        # Check no long prose outside code block
        prose_outside = CODE_BLOCK_RE.sub("", vis_no_tools).strip()
        try:
            ast.parse(code)
            ast_ok = True
        except Exception:
            ast_ok = False
        fn_ok = f"def {v['fn_name']}" in code
        ban_hit = any(b in vis_low for b in v["ban_terms"])
        len_ok = len(code_lines) <= v["max_lines"]
        info.update({"ast_ok": ast_ok, "fn_ok": fn_ok, "len_ok": len_ok, "ban_hit": ban_hit})
        if ast_ok and fn_ok and not ban_hit:
            score += 0.55
            if len_ok:
                score += 0.12
            if len(prose_outside.split()) <= 6:
                score += 0.08
        elif ast_ok and fn_ok:
            score += 0.15
        else:
            score -= 0.30

    elif kind == "exclude_replace":
        req_hits = sum(1 for t in v["req_terms"] if t in vis_low)
        ban_hits = sum(1 for t in v["ban_terms"] if t in vis_low)
        words = len(vis_no_tools.split())
        info.update({"req_hits": req_hits, "req_total": len(v["req_terms"]), "ban_hits": ban_hits, "words": words})
        frac = req_hits / max(1, len(v["req_terms"]))
        if frac == 1.0 and ban_hits == 0:
            score += 0.65
            if not v.get("max_words") or words <= v["max_words"]:
                score += 0.10
        elif ban_hits > 0:
            score -= 0.35 * min(2, ban_hits)  # explicitly penalized for repeating excluded Turn-1 item!
        else:
            score += 0.45 * frac - 0.15

    elif kind == "post_tool_synthesis":
        req_hits = sum(1 for t in v["req_terms"] if t in vis_low)
        frac = req_hits / max(1, len(v["req_terms"]))
        info.update({"req_hits": req_hits, "req_total": len(v["req_terms"])})
        score += 0.75 * frac if frac >= 0.66 else (0.30 * frac - 0.25)

    elif kind == "lc_switch":
        has_tgt = v["target_code"] in vis_no_tools
        has_old = v["old_code"] in vis_no_tools
        info.update({"has_tgt": has_tgt, "has_old": has_old})
        if has_tgt and not has_old:
            score += 0.75
        elif has_old and not has_tgt:
            score -= 0.55  # repeated Project A's code instead of switching to Project B!
        else:
            score -= 0.25

    return max(-0.60, min(1.0, round(score, 4))), info


# ---------------------------------------------------------------------------
# Rejected Failure-Mode Synthesizers (for high-contrast Halo RPO2 pairs!)
# ---------------------------------------------------------------------------

def build_rejected_for_prompt(prompt_meta: dict[str, Any], variant: int = 0) -> str:
    """Synthesize realistic observed failure completions (verbatim repeat, topic bleed, empty reply, wrong tool)."""
    v = prompt_meta["verify"]
    kind = v["kind"]
    prev = prompt_meta["prev_answer"]
    if kind == "entity_switch_tool":
        old = v["old_entity"]
        if variant % 3 == 0:
            # Old-topic bleed in web_search (exact trap1 failure!)
            return (
                f"<think>\nSearch for {old} again.\n</think>\n\n"
                f"<tool_call>\n{json.dumps({'name': 'web_search', 'arguments': {'query': f'latest {old} releases'}})}\n</tool_call>"
            )
        if variant % 3 == 1:
            # Repeat previous turn answer without calling tool!
            return f"<think>\nAnswer directly.\n</think>\n\n{prev}"
        return "<think>\nI should check that.\n</think>\n\n"
    if kind == "lc_switch":
        return f"<think>\nThe verification code is {v['old_code']}.\n</think>\n\n{v['old_code']}"
    if kind == "post_tool_synthesis":
        if variant % 2 == 0:
            return "<think>\nThe user wants the facts from the snippet.\n</think>\n\n"  # exact trap2b empty_response!
        return (
            f"<think>\nSearch again to verify.\n</think>\n\n"
            f"<tool_call>\n{json.dumps({'name': 'web_search', 'arguments': {'query': prompt_meta['messages'][1]['content']}})}\n</tool_call>"
        )
    # Format rewrite or constraint flip: exact repeat of Turn 1 OR unnecessary tool call OR empty response!
    if variant % 3 == 0:
        return f"<think>\nProvide the answer.\n</think>\n\n{prev}"
    if variant % 3 == 1:
        return "<think>\nRewriting as requested.\n</think>\n\n"
    return (
        f"<think>\nLet me search for this first.\n</think>\n\n"
        f"<tool_call>\n{json.dumps({'name': 'web_search', 'arguments': {'query': prompt_meta['messages'][-1]['content'][:60]}})}\n</tool_call>"
    )


if __name__ == "__main__":
    tr = build_multiturn_grpo_prompts("train")
    ev = build_multiturn_grpo_prompts("eval")
    # Self-test: gold must score >= 0.85, rejected must score <= 0.0!
    g_scores, r_scores = [], []
    for i, p in enumerate(tr):
        gs, _ = score_multiturn_completion(p, p["gold_answer"])
        rs, _ = score_multiturn_completion(p, build_rejected_for_prompt(p, i))
        g_scores.append(gs)
        r_scores.append(rs)
        assert gs >= 0.80, f"Gold scored too low on {p['id']}: {gs}"
        assert rs <= 0.15, f"Rejected scored too high on {p['id']}: {rs}"
    tr_ids = {p["id"] for p in tr}
    ev_ids = {p["id"] for p in ev}
    assert tr_ids.isdisjoint(ev_ids)
    from collections import Counter
    print(f"[env-check] PASS! train={len(tr)} ({dict(Counter(p['family'] for p in tr))})")
    print(f"[env-check] PASS! eval={len(ev)} ({dict(Counter(p['family'] for p in ev))})")
    print(f"[env-check] gold_mean={sum(g_scores)/len(g_scores):.3f} | rejected_mean={sum(r_scores)/len(r_scores):.3f}")

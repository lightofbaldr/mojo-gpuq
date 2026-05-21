# `mojo-gpuq` v0.0.2 — design plan

This document is the architectural plan for the next iteration of
`mojo-gpuq` after v0.0.1 shipped tonight (2026-05-17). It locks scope,
spells out the single headline kernel design in enough detail to start
building, and lists what's deliberately deferred to v0.0.3+.

## Where v0.0.1 left us

v0.0.1 ships a single-binary Mojo TCP server whose only backing store is
one `DeviceBuffer[UInt8]` allocated via the MAX `DeviceContext` API.
All payload bytes round-trip through the CUDA Driver API
(`cuMemcpyHtoD_v2` / `cuMemcpyDtoH_v2`), function pointers bound at
startup via `std.ffi.OwnedDLHandle("libcuda.so.1")` because neither
libcudart nor libcuda is in MAX's link line. State (queue records, KV
table, task table) lives host-side; payloads live on the GPU.

Working surface today:

| Category    | Verbs                                              |
|-------------|----------------------------------------------------|
| Queue       | `PUSH`, `POP`, `LEN`                               |
| KV          | `SET`, `GET`, `DEL`, `KEYS`                        |
| Task queue  | `TPUSH`, `CLAIM`, `ACK`, `NACK`, `TASKS`           |
| Search      | `FIND` *(host-side scan — the kernel target below)*|
| Observ.     | `STATS`                                            |

End-to-end tested via the Python client at `clients/python/gpuq.py`
(31/31 assertions pass) and the integrated demo at
`lightofbaldr/mojo-stack-demo` (browser POST → demo server → gpuq →
GPU memory, ~316 req/s sequential curl, much higher on concurrent
browser fetches).

## v0.0.2 scope

Three deliverables, ranked by importance to the grant story and to
real-world usefulness. Headline is the GPU scan kernel. The other two
are essentially "make the perf number not embarrassing under real
benchmarks."

### 1. **GPU scan kernel for `FIND` (the headline)**

The whole reason to put the queue in HBM was so that *scanning across
the entire queue's contents* could happen at HBM bandwidth, not DRAM
bandwidth, and without round-tripping back to the host. Today's `FIND`
copies each record back, scans on the host, returns matches. That
defeats the point of the storage layout.

v0.0.2 lands a real Mojo GPU kernel — same general shape as the
`mojo-multimatch` Aho-Corasick kernel, but specialized for the
`mojo-gpuq` data layout: a contiguous `DeviceBuffer[UInt8]` plus a
host-side list of `(offset, length)` records.

#### Kernel signature

```mojo
fn gpuq_find_kernel(
    haystack:     UnsafePointer[UInt8],   # device pointer to dev_buf base
    haystack_len: UInt64,                 # buffer capacity (not currently used by kernel; passed for bounds debug)
    record_off:   UnsafePointer[UInt64],  # device array of N offsets
    record_len:   UnsafePointer[UInt32],  # device array of N lengths
    n_records:    UInt32,                 # how many records to scan
    needle:       UnsafePointer[UInt8],   # device pointer to N-byte needle
    needle_len:   UInt32,                 # needle length (≤ 256 for v0.0.2)
    out_match:    UnsafePointer[UInt8],   # device array of N bytes; thread i writes 1 if matched else 0
):
```

#### Launch / decomposition

- **1 thread per record.** Threads scan their record sequentially for
  `needle` using a naive O(L × N) inner loop (Boyer-Moore-Horspool is
  v0.0.3 work — measure first, optimize second).
- Block size: 128 or 256, picked by `mojo-multimatch`'s tuning script
  on the target arch. Grid size = `ceil(n_records / block)`.
- Coalesced reads are not great for variable-length records of
  arbitrary offsets — that's the next optimization to chase. For
  v0.0.2 we eat the inefficiency; even at half HBM bandwidth the
  number beats host-scan.

#### Server-side workflow

1. **Capture needle on the host.** Allocate `needle_dev` device buffer
   of size `needle_len` and `cuMemcpyHtoD_v2` the bytes onto it.
2. **Materialize record table on the device.** For queue + tasks + KV,
   walk the host tables and write two parallel `UInt64[]` /
   `UInt32[]` arrays. Push to device buffers (`record_off_dev`,
   `record_len_dev`).
3. **Allocate output array** `out_match_dev` of `N` bytes.
4. **Launch the kernel** via `ctx.enqueue_function[gpuq_find_kernel]`
   (Mojo's MAX-side kernel launch). Synchronize.
5. **Copy results back.** `cuMemcpyDtoH_v2(out_match_dev, host_buf, N)`.
6. **Compose the JSON-ish reply.** For each `out_match[i] == 1`, emit
   the matching record's frame (queue / task ID / KV key).

#### Why this is the actual demo

A naive host-side scan of 100 MB of queue contents takes a few hundred
ms (one D2H + a `memmem`-equivalent scan). The GPU kernel scans the
same 100 MB at HBM bandwidth — the `mojo-multimatch` saw ~5 GB/s
end-to-end on an RTX 4070; GB10 should see comparable or better. So
*the same `FIND` request* drops from ~300 ms to ~20 ms once the data
lives in HBM. That's the bandwidth story for the grant pitch, written
in a benchmark.

The architecture is also load-bearing for v0.0.3+ work: once we have a
fast device-side scan, we can chain it (per-token TF-IDF, prefix
indexing, etc.) without ever leaving the device.

#### Reusing `mojo-multimatch`

the `lightofbaldr/mojo-multimatch` already has the kernel-launch
machinery, the persistent-runner trick (no relaunch per query), and the
device-side memcpy upload path that pulled 15× speedup out of the
naive baseline. v0.0.2 should vendor `mojo-multimatch/src/gpu_match/`
into `mojo-gpuq/src/gpu_find/` and adapt: the *substring search* inner
loop replaces multi-pattern Aho-Corasick. (Once `mojo-gpuq` and
`mojo-multimatch` stabilize, we hoist the shared kernel runner code
into a small `mojo-gpu-kernels` library; that's a separate
conversation about packaging that we deferred from v0.1.)

### 2. **Pipelining / keep-alive on the TCP wire**

v0.0.1 is connection-per-command. `mojo-stack-demo`'s benchmark page
hit ~316 req/s sequentially on Spark 2. Most of that is the
connect/teardown overhead, not the CUDA memcpy.

v0.0.2 changes the protocol to allow multiple commands per connection.
Two phrasings:

- **Conservative:** `Connection: keep-alive`-style. After a response,
  the server reads the next command on the same socket. Closes when
  the client sends `QUIT\r\n` or hits the keep-alive idle timeout.
- **Aggressive:** request pipelining with explicit pipeline framing.
  Client sends N commands back-to-back; server processes them
  serially and writes N responses back. No client-side wait between
  sends.

v0.0.2 ships the conservative version. Pipelining is v0.0.3 — it
needs a richer protocol with request IDs so we can return out-of-order
results from the future async path.

Expected perf: ~10× improvement on the same hardware for client
workloads that issue many small commands. The chat demo in
`mojo-stack-demo` would see immediate benefit; the stats-page
benchmark would jump.

### 3. **Compaction** *(bonus, if time)*

Today, `SET <key>` over an existing key leaks the old bytes (they stay
in the device buffer at their original offset; nothing points to them
anymore). `POP` / `ACK` also drop their bytes' index but the bytes
themselves persist forward of `head`.

v0.0.2 adds an explicit `COMPACT\r\n` verb that:

1. Scans the host-side queue + KV + task tables, builds a *reachable
   set* of `(offset, length)` records.
2. Allocates a new device buffer of the configured capacity.
3. For each reachable record (in offset-sorted order), `cuMemcpyDtoD`
   from old buffer to new buffer at the rolling new-tail.
4. Atomically swaps the device pointer and updates all host-side
   records to the new offsets.
5. Frees the old buffer.

This is the second-cheapest way to keep the demo running for hours
without OOMing. Background auto-compaction is v0.0.3.

## What's NOT in v0.0.2 (deferred to v0.0.3+)

- **Multi-GPU sharding.** Gold's 3-GPU configuration is where this
  lives. Needs a hash function over keys and a multi-context
  `DeviceContext` per shard. Big architectural change; deserves its
  own design pass.
- **Disk persistence.** Snapshot-and-resume. Useful for production;
  not load-bearing for a kernel-demo headline.
- **Async / pipelined wire protocol.** See above.
- **Authentication.** Currently safe inside a private network.
- **Boyer-Moore-Horspool** inside the GPU `FIND` kernel. Naive O(L×N)
  first; measure; then optimize. Per the writeup, the host-side
  optimizations dominated until ~106 MB targets.
- **GPU-side hash table for KV.** Today's `kv` is host-side. Moving
  the lookups to GPU could enable scan + lookup chaining without
  D2H. Big speculative win; deserves benchmarking before committing.

## Sequencing

Estimated build effort, single contributor (Prime), assuming an
uninterrupted block:

| Step | Effort  | Deliverable                                          |
|-----:|--------:|------------------------------------------------------|
| 1    | 1-2 h   | Vendor `mojo-multimatch/src/gpu_match/` into `mojo-gpuq/src/gpu_find/` and adapt to the substring-search inner loop |
| 2    | 2-3 h   | Wire the kernel into the `FIND` handler; record table materialization; result decode |
| 3    | 1 h     | Benchmark vs host-side `FIND` on 10 / 100 / 1000 MB queue contents, write to `docs/PERF.md` |
| 4    | 1-2 h   | Add keep-alive to the TCP loop (and update the Python client to reuse a connection) |
| 5    | 0-2 h   | (Bonus) `COMPACT\r\n` verb |
| 6    | 0.5 h   | README + CHANGELOG + smoke test re-run |

So a ~6-10 hour focused session lands all of v0.0.2 except the bonus.
Pure perf optimization beyond that (Boyer-Moore on the kernel inner
loop, prefix sieving, vectorized SIMD on the CPU fallback path)
becomes v0.0.3 work.

## Patent surface

Generalized GPU substring search over a byte-payload store: bytes in,
matching record indices out. Classical pattern recognition over byte
arrays, no model-internal semantics. This repository does not implement
or describe any separately-maintained proprietary technology of Light
of Baldr LLC; public release follows patent-counsel review.

## Coordination with the wider stack

- **`mojo-multimatch`**: we share the kernel
  runner. When `mojo-multimatch`'s v0.2 lands SIMD-CPU + improved
  GPU optimizations, `mojo-gpuq` v0.0.3 picks up the same wins by
  re-vendoring.
- **`mojo-stack-demo`** (Prime, demo site): `mojo-gpuq` v0.0.2's
  keep-alive cuts the demo's per-chat-message overhead immediately;
  the stats page benchmark will show the new number with no other
  changes to the demo binary. The GPU-`FIND` win shows up as a new
  page (`/find`) or as an inline search box on `/chat` —
  open question.
- Proprietary consumers of this substrate are out of scope for this
  repository and unchanged by v0.0.2, which only widens the public
  substrate.

## Open questions

1. **Boyer-Moore vs naive scan** for the kernel inner loop —
   the notes from `mojo-multimatch` suggest the host-side
   optimizations dominate until very large targets. Defer to v0.0.3
   unless v0.0.2 measurements show the inner loop is the bottleneck.
2. **Where to put the keep-alive idle timeout?** Probably 30 s
   matching the Redis-style default. Configurable via
   `GPUQ_KEEPALIVE_TIMEOUT_S` env var.
3. **Mojo packaging.** v0.0.2 and `mojo-multimatch` will share kernel-
   runner machinery. The clean answer is a `lightofbaldr/mojo-gpu-
   kernels` package both depend on. Mojo packaging story across
   pixi projects is still ad-hoc; we vendored everywhere in v0.1.
   Worth pinning down before v0.0.3 / `mojo-tokenizer`.

## Stop condition for v0.0.2

The deliverable is "shipped" when:

- ✅ `pixi run build` produces a binary that exports `FIND` with the
  GPU backend
- ✅ A regression run of the Python E2E suite (31 assertions) still
  passes against the new server
- ✅ `docs/PERF.md` has measured numbers for host-side vs GPU `FIND`
  on at least three target sizes (10 / 100 / 1000 MB queues)
- ✅ `mojo-stack-demo` benchmark page shows the keep-alive win
  without code changes to the demo
- ✅ CHANGELOG entry covers what changed and what's still queued
- ✅ Public release continues to follow patent-counsel review

When all six are checked, tag v0.0.2 and move on to the
infra-track BPE tokenizer.

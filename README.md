# mojo-gpuq

A tiny pure-Mojo queue / KV / task-queue server that keeps **all of
its payload data in GPU memory**. Like Python's `rq`, but the store
lives on HBM instead of in Redis. Clients connect over TCP; the server
holds one large `DeviceBuffer[UInt8]` and uses CUDA `cuMemcpy` for
every read/write.

```
   client (any language)
        │  TCP :6379  (text protocol, RESP-inspired)
        ▼
   ┌────────────────────┐
   │  mojo-gpuq server  │  ← pure Mojo binary
   │   queue · kv ·     │  ← host-side metadata
   │   tasks · find     │
   └─────────┬──────────┘
             │  cuMemcpyHtoD / cuMemcpyDtoH
             ▼
   ┌────────────────────┐
   │ DeviceBuffer[u8]   │  ← payloads only live here
   │   (1 GiB default)  │
   └────────────────────┘
            on the GPU
```

## Why this exists

- **Bandwidth.** HBM on Blackwell-class hardware is ~3 TB/s.
  DDR5 is ~100 GB/s. For hot data flowing between producers and
  workers, putting the queue in HBM is a real bandwidth story.
- **Co-location.** If the workers are themselves ML kernels, the
  data is already on the device they'll consume it from — no PCIe
  round-trip back to host RAM.
- **Different shape.** A queue / KV / task store with the same
  semantic surface as Redis but a GPU-resident backing buffer.
  A small but useful pattern that nothing else in the Mojo
  ecosystem currently provides.

## What v0.0.1 covers

| Category | Verbs | Status |
|---|---|---|
| Queue | `PUSH`, `POP`, `LEN` | ✅ |
| KV | `SET`, `GET`, `DEL`, `KEYS` | ✅ |
| Task queue | `TPUSH`, `CLAIM`, `ACK`, `NACK`, `TASKS` | ✅ |
| Search | `FIND` (substring across queue + tasks + KV) | ✅ host-side |
| Stats | `STATS` | ✅ |
| Python client | `clients/python/gpuq.py` | ✅ |
| End-to-end test | `tests/test_python_client.py` (31 assertions) | ✅ |
| Benchmark | `tests/bench.py` | ✅ |

All payloads round-trip through the GPU device buffer — bytes pushed
land at `dev_base + tail_offset` via `cuMemcpyHtoD_v2`, bytes popped
come back via `cuMemcpyDtoH_v2`.

## Quick start

```bash
# Build the server (Mojo 1.0.0b2 on linux-aarch64 or linux-x86_64).
pixi run build       # → build/gpuq-server

# Run it. Memory cap and port are env-controlled.
GPUQ_CAPACITY_MB=1024 GPUQ_PORT=6379 ./build/gpuq-server

# In another terminal:
python3 tests/test_python_client.py   # 31 assertions, all pass
python3 tests/bench.py                # ~20k ops/sec on Spark 2
```

## Python client

```python
from gpuq import GpuQueue
q = GpuQueue("localhost", 6379)

# queue
q.push(b"job-1")
q.pop()                            # → b"job-1"

# kv
q.set("user:42", b'{"name":"adam"}')
q.get("user:42")                   # → b'{"name":"adam"}'
q.keys()                           # → ["user:42"]
q.delete("user:42")

# task queue
tid = q.tpush(b"resize image #42")
claimed = q.claim()                # → (tid, b"resize image #42")
q.ack(tid)                         # or q.nack(tid) to retry

# cross-store substring search
q.find(b"banana")                  # → [("Q", "0", 12), ("K", "doc:1", 19), ...]

q.stats()                          # → Stats(capacity=..., tail=..., ...)
```

## Wire protocol

One command per TCP connection (v0.0.1 — pipelining is on the v0.0.2
list). Text request line followed by an optional raw byte payload.
RESP-style framed responses.

```
PUSH N\r\n<N bytes>            → +OK <offset>\r\n
POP\r\n                        → $N\r\n<N bytes>\r\n        | $-1\r\n
LEN\r\n                        → :<count>\r\n

SET <key> N\r\n<N bytes>       → +OK\r\n
GET <key>\r\n                  → $N\r\n<N bytes>\r\n        | $-1\r\n
DEL <key>\r\n                  → :1\r\n  |  :0\r\n
KEYS\r\n                       → *N\r\n  + N lines of $klen\r\n<key>\r\n

TPUSH N\r\n<N bytes>           → +OK <task_id>\r\n
CLAIM\r\n                      → +OK <id> <N>\r\n<N bytes>\r\n | $-1\r\n
ACK <id>\r\n                   → :1\r\n  |  :0\r\n
NACK <id>\r\n                  → :1\r\n  |  :0\r\n
TASKS\r\n                      → *N\r\n  + N lines of "<id> <status> <length>\r\n"

FIND N\r\n<needle bytes>       → *N\r\n  + N lines of "+<Q|T|K> <id> <length>\r\n"

STATS\r\n                      → +OK capacity=N tail=N queue_count=N
                                     queue_bytes=N kv_count=N\r\n
```

## Benchmark (Spark 2 / GB10, 1 GiB device buffer, 256-byte payloads)

```
PUSH      n=1000  elapsed=0.049s   20,602 ops/s
POP       n=1000  elapsed=0.057s   17,563 ops/s
SET       n=1000  elapsed=0.048s   20,632 ops/s
GET       n=1000  elapsed=0.057s   17,535 ops/s
DEL       n=1000  elapsed=0.045s   22,275 ops/s
TPUSH     n=1000  elapsed=0.047s   21,249 ops/s
CLAIM     n=1000  elapsed=0.060s   16,530 ops/s
```

The bottleneck is **connection setup**, not HBM bandwidth. Each
operation today opens a fresh TCP connection. With pipelining /
keep-alive (v0.0.2) we expect a ~10× improvement on the same hardware.

## Architecture / design notes

- **Append-only allocation.** PUSH, SET, and TPUSH all advance
  `tail_offset`. Old values become unreachable after overwrite —
  we leak bytes in v0.0.1; compaction lands in v0.0.2.

- **Host-side metadata, device-side payloads.** The Dict (KV) and
  the FIFO queue both store `(offset, length)` records on the host.
  Only the actual bytes live on the GPU. That keeps per-request
  bookkeeping cheap and lets the server multiplex queue / KV / tasks
  through one device buffer.

- **CUDA Driver API, not Runtime.** Neither libcuda nor libcudart is
  in MAX's default link line. The server `dlopen`s `libcuda.so.1`
  at startup and binds `cuMemcpyHtoD_v2` / `cuMemcpyDtoH_v2` via
  `std.ffi.OwnedDLHandle.get_function[...]`. Function pointers live
  in `ServerState`. (Same pattern we used in `mojo-cudart-shim`.)

- **No module-level mutables.** Mojo 1.0 disallows `var` at module
  scope; all state lives in `ServerState`, which is created once in
  `main()` and threaded through the accept loop.

## v0.0.2 roadmap

- **Pipelining / keep-alive.** Drop the connection-per-command rule
  so a single client can stream commands without TCP overhead per op.
- **GPU scan kernel for FIND.** Today FIND copies every record back
  to host and scans there. The real perf story is launching one Mojo
  GPU kernel that scans all records in parallel against the needle
  while the data never leaves the device.
- **Compaction.** Reclaim the bytes left behind by SET overwrites
  and POP/ACK drains. Move-and-rebase pointers.
- **Multi-GPU sharding.** Gold has 3 GPUs; partition the keyspace by
  hash and let one server front all three devices.
- **Persistence.** Periodic snapshot of (device buffer + host
  metadata) to disk; reload at startup.
- **Authentication.** A simple shared-secret on connect, gated by
  env var. The current build is unauthenticated; safe on a private
  VPC, not safe on the open internet.

## Patent / publication

This repository is a general-purpose byte-payload queue/KV/task store,
released under Apache-2.0. It does not implement or describe any
separately-maintained proprietary technology of Light of Baldr LLC.

## License

Apache-2.0. See `LICENSE`.

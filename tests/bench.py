"""Quick throughput benchmark for mojo-gpuq.

Pushes N messages of M bytes each, pops them, reports timings. Also runs
a SET / GET phase to measure KV throughput.

Each command in v0.0.1 is a fresh TCP connection (no pipelining yet), so
these numbers are bounded by socket setup overhead, not by HBM bandwidth.
The point of the benchmark is to (a) prove the round-trip semantics scale
and (b) give a baseline to improve on once we add keep-alive + pipelining.
"""

from __future__ import annotations

import os
import sys
import time

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "clients", "python"))

from gpuq import GpuQueue


def bench(name: str, n: int, fn) -> None:
    t0 = time.perf_counter()
    for i in range(n):
        fn(i)
    elapsed = time.perf_counter() - t0
    ops_per_s = n / elapsed if elapsed > 0 else 0
    print(f"{name:24s}  n={n}  elapsed={elapsed:6.3f}s  rate={ops_per_s:8.0f} ops/s")


def main() -> int:
    q = GpuQueue()

    # Drain.
    while q.pop() is not None:
        pass
    for k in q.keys():
        q.delete(k)

    N = 1000
    SIZE = 256
    payload = b"x" * SIZE

    print(f"Payload size: {SIZE} bytes\n")

    bench("PUSH",  N, lambda i: q.push(payload))
    bench("POP",   N, lambda i: q.pop())

    bench("SET",   N, lambda i: q.set(f"k:{i}", payload))
    bench("GET",   N, lambda i: q.get(f"k:{i}"))
    bench("DEL",   N, lambda i: q.delete(f"k:{i}"))

    bench("TPUSH", N, lambda i: q.tpush(payload))
    bench("CLAIM", N, lambda i: q.claim())
    # Don't bother to ack — we just want the claim-side rate.

    print()
    print("Note: each operation opens a fresh TCP connection (v0.0.1)")
    print("and the host buffer staging adds ~2 syscalls per request.")
    print("HBM bandwidth is not the bottleneck here — connection setup is.")
    return 0


if __name__ == "__main__":
    sys.exit(main())

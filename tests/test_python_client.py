"""End-to-end exercise of the protocol via the Python client.

Assumes a `gpuq-server` is running on localhost:6379. We exercise:
  - queue (PUSH / POP / LEN)
  - KV (SET / GET / DEL / KEYS)
  - tasks (TPUSH / CLAIM / ACK / NACK / TASKS)
  - cross-store search (FIND)
  - stats

Returns non-zero if anything fails.
"""

from __future__ import annotations

import os
import sys
import time

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "clients", "python"))

from gpuq import GpuQueue, GpuqError


def assert_eq(name: str, got, want):
    if got != want:
        print(f"[FAIL] {name}")
        print(f"  got:  {got!r}")
        print(f"  want: {want!r}")
        return 1
    print(f"[ok] {name}")
    return 0


def main() -> int:
    q = GpuQueue()
    fails = 0

    # Drain anything left over from prior runs.
    while q.pop() is not None:
        pass
    for key in q.keys():
        q.delete(key)
    for tid, _, _ in q.tasks():
        q.ack(tid)

    # ── queue
    q.push(b"job-1")
    q.push(b"job-2")
    fails += assert_eq("queue length=2",  q.length(), 2)
    fails += assert_eq("pop job-1",        q.pop(),    b"job-1")
    fails += assert_eq("pop job-2",        q.pop(),    b"job-2")
    fails += assert_eq("pop empty",        q.pop(),    None)
    fails += assert_eq("queue length=0",  q.length(), 0)

    # ── KV
    q.set("user:42", b'{"name":"adam"}')
    q.set("user:43", b'{"name":"bob"}')
    fails += assert_eq("get user:42",  q.get("user:42"),  b'{"name":"adam"}')
    fails += assert_eq("get user:43",  q.get("user:43"),  b'{"name":"bob"}')
    fails += assert_eq("get missing",  q.get("missing"),  None)
    fails += assert_eq("keys size=2",  len(q.keys()),     2)
    fails += assert_eq("delete u:42",  q.delete("user:42"), True)
    fails += assert_eq("delete twice", q.delete("user:42"), False)
    fails += assert_eq("keys size=1",  len(q.keys()),     1)
    q.delete("user:43")

    # ── tasks
    t1 = q.tpush(b"send email to alice")
    t2 = q.tpush(b"resize image #42")
    fails += assert_eq("task ids monotone", t2 > t1, True)
    fails += assert_eq("tasks size=2", len(q.tasks()), 2)

    claimed = q.claim()
    fails += assert_eq("claim returns t1",         claimed[0],          t1)
    fails += assert_eq("claim payload matches",    claimed[1],          b"send email to alice")
    statuses = {tid: status for tid, status, _ in q.tasks()}
    fails += assert_eq("t1 status=CLAIMED",        statuses[t1],        "CLAIMED")
    fails += assert_eq("t2 status=PENDING",        statuses[t2],        "PENDING")

    fails += assert_eq("ack t1",                   q.ack(t1),           True)
    fails += assert_eq("tasks size=1",             len(q.tasks()),      1)

    fails += assert_eq("nack t2",                  q.nack(t2),          True)
    statuses = {tid: status for tid, status, _ in q.tasks()}
    fails += assert_eq("t2 nacked -> PENDING",     statuses[t2],        "PENDING")
    re_claimed = q.claim()
    fails += assert_eq("re-claim t2",              re_claimed[0],       t2)
    q.ack(t2)
    fails += assert_eq("tasks empty",              len(q.tasks()),      0)

    # ── FIND across queue + KV + tasks
    q.push(b"the quick brown fox jumps over banana")
    q.push(b"apple pie and brown sugar")
    q.set("doc:1", b"banana bread recipe")
    q.tpush(b"order more bananas from supplier")

    matches = q.find(b"banana")
    fails += assert_eq("find banana count=3",      len(matches),        3)
    kinds = sorted(m[0] for m in matches)
    fails += assert_eq("find covers Q/T/K",        kinds,               ["K", "Q", "T"])

    matches = q.find(b"apple")
    fails += assert_eq("find apple count=1",       len(matches),        1)
    fails += assert_eq("apple match in queue",     matches[0][0],       "Q")

    fails += assert_eq("find missing count=0",     len(q.find(b"zzz")), 0)

    # ── stats
    stats = q.stats()
    fails += assert_eq("stats has capacity",       stats.capacity > 0,  True)
    fails += assert_eq("stats kv_count=1",         stats.kv_count,      1)

    print("---")
    if fails == 0:
        print("ALL PASS")
        return 0
    print(f"{fails} failure(s)")
    return 1


if __name__ == "__main__":
    sys.exit(main())

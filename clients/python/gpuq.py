"""gpuq.py — a tiny Python client for mojo-gpuq.

The wire protocol is intentionally simple: one command per TCP
connection, text request line followed by an optional raw payload,
text response line followed by an optional raw payload.

Usage:

    from gpuq import GpuQueue
    q = GpuQueue(host="localhost", port=6379)

    # Queue
    q.push(b"job-1")
    payload = q.pop()                # -> b"job-1"  (or None if empty)

    # KV
    q.set("user:42", b"{...}")
    blob = q.get("user:42")          # -> b"{...}" (or None)
    q.delete("user:42")              # -> True/False
    q.keys()                         # -> ["user:42", ...]

    # Tasks
    task_id = q.tpush(b"send email")
    claimed = q.claim()              # -> (id, payload) or None
    q.ack(task_id)
    q.nack(task_id)
    q.tasks()                        # -> [(id, status, length), ...]

    # Cross-store substring search (host-side for now).
    q.find(b"banana")                # -> [("Q", "1", 11), ("T", "5", 8), ...]

    q.stats()                        # -> {"capacity": ..., "tail": ..., ...}
"""

from __future__ import annotations

import socket
from dataclasses import dataclass
from typing import Iterable, Optional


class GpuqError(RuntimeError):
    pass


def _send_command(host: str, port: int, request: bytes, timeout: float = 5.0) -> bytes:
    """Send `request` on a fresh connection, read all bytes back, return them."""
    with socket.create_connection((host, port), timeout=timeout) as s:
        s.sendall(request)
        s.shutdown(socket.SHUT_WR)
        chunks: list[bytes] = []
        while True:
            c = s.recv(65536)
            if not c:
                break
            chunks.append(c)
        return b"".join(chunks)


def _split_first_line(blob: bytes) -> tuple[bytes, bytes]:
    """Split a response on its first CRLF — header line vs. rest."""
    i = blob.find(b"\r\n")
    if i < 0:
        return blob, b""
    return blob[:i], blob[i + 2:]


def _expect_ok(blob: bytes) -> str:
    """Verify a '+OK ...' response, return the trailing string (or '')."""
    line, _ = _split_first_line(blob)
    if line.startswith(b"-ERR"):
        raise GpuqError(line[5:].decode(errors="replace"))
    if not line.startswith(b"+OK"):
        raise GpuqError(f"unexpected response: {line!r}")
    return line[3:].lstrip(b" ").decode()


def _read_bulk(blob: bytes) -> Optional[bytes]:
    """Parse '$N\\r\\n<N bytes>\\r\\n' or '$-1\\r\\n'."""
    line, rest = _split_first_line(blob)
    if not line.startswith(b"$"):
        raise GpuqError(f"expected bulk response, got {line!r}")
    n = int(line[1:])
    if n < 0:
        return None
    if len(rest) < n:
        raise GpuqError("short bulk read")
    return rest[:n]


def _read_int(blob: bytes) -> int:
    line, _ = _split_first_line(blob)
    if not line.startswith(b":"):
        raise GpuqError(f"expected integer response, got {line!r}")
    return int(line[1:])


def _read_array(blob: bytes) -> list[bytes]:
    """Parse '*N\\r\\n' followed by N lines (whole lines, CRLF stripped)."""
    line, rest = _split_first_line(blob)
    if not line.startswith(b"*"):
        raise GpuqError(f"expected array response, got {line!r}")
    n = int(line[1:])
    out: list[bytes] = []
    cur = rest
    while len(out) < n:
        nl, cur = _split_first_line(cur)
        out.append(nl)
    return out


@dataclass
class Stats:
    capacity: int
    tail: int
    queue_count: int
    queue_bytes: int
    kv_count: int


class GpuQueue:
    def __init__(self, host: str = "localhost", port: int = 6379, *, timeout: float = 5.0):
        self.host = host
        self.port = port
        self.timeout = timeout

    def _send(self, request: bytes) -> bytes:
        return _send_command(self.host, self.port, request, self.timeout)

    # ── queue ───────────────────────────────────────────────────────────
    def push(self, payload: bytes) -> int:
        """Append payload to the queue, return its GPU byte offset."""
        resp = self._send(f"PUSH {len(payload)}\r\n".encode() + payload)
        return int(_expect_ok(resp))

    def pop(self) -> Optional[bytes]:
        """Return the head item's bytes, or None if the queue is empty."""
        return _read_bulk(self._send(b"POP\r\n"))

    def length(self) -> int:
        return _read_int(self._send(b"LEN\r\n"))

    # ── kv ──────────────────────────────────────────────────────────────
    def set(self, key: str, value: bytes) -> None:
        resp = self._send(f"SET {key} {len(value)}\r\n".encode() + value)
        _expect_ok(resp)

    def get(self, key: str) -> Optional[bytes]:
        return _read_bulk(self._send(f"GET {key}\r\n".encode()))

    def delete(self, key: str) -> bool:
        return _read_int(self._send(f"DEL {key}\r\n".encode())) == 1

    def keys(self) -> list[str]:
        """Return the KV key list."""
        # KEYS returns "*N\r\n" + N times "$len\r\n<key>\r\n"
        blob = self._send(b"KEYS\r\n")
        line, rest = _split_first_line(blob)
        n = int(line[1:])
        out: list[str] = []
        cur = rest
        for _ in range(n):
            header, cur = _split_first_line(cur)  # "$klen"
            klen = int(header[1:])
            key = cur[:klen].decode()
            cur = cur[klen + 2:]  # consume key + trailing CRLF
            out.append(key)
        return out

    # ── tasks ───────────────────────────────────────────────────────────
    def tpush(self, payload: bytes) -> int:
        """Create a PENDING task. Returns the task ID."""
        resp = self._send(f"TPUSH {len(payload)}\r\n".encode() + payload)
        return int(_expect_ok(resp))

    def claim(self) -> Optional[tuple[int, bytes]]:
        """Atomically claim the oldest PENDING task. Returns (id, payload)
        or None if there are no pending tasks."""
        blob = self._send(b"CLAIM\r\n")
        line, rest = _split_first_line(blob)
        if line.startswith(b"$-1"):
            return None
        if not line.startswith(b"+OK "):
            raise GpuqError(f"unexpected CLAIM response: {line!r}")
        # "+OK <id> <length>"
        parts = line[4:].split(b" ")
        task_id = int(parts[0])
        length = int(parts[1])
        return task_id, rest[:length]

    def ack(self, task_id: int) -> bool:
        return _read_int(self._send(f"ACK {task_id}\r\n".encode())) == 1

    def nack(self, task_id: int) -> bool:
        return _read_int(self._send(f"NACK {task_id}\r\n".encode())) == 1

    def tasks(self) -> list[tuple[int, str, int]]:
        """Return [(id, status, length), ...] for everything in the table."""
        lines = _read_array(self._send(b"TASKS\r\n"))
        out: list[tuple[int, str, int]] = []
        for line in lines:
            parts = line.split(b" ")
            out.append((int(parts[0]), parts[1].decode(), int(parts[2])))
        return out

    # ── search ──────────────────────────────────────────────────────────
    def find(self, needle: bytes) -> list[tuple[str, str, int]]:
        """Substring search across queue + tasks + KV. Returns a list of
        (kind, identifier, length) — kind is 'Q' / 'T' / 'K'."""
        lines = _read_array(self._send(f"FIND {len(needle)}\r\n".encode() + needle))
        out: list[tuple[str, str, int]] = []
        for line in lines:
            # "+<kind> <id-or-pos> <length>"
            kind = line[1:2].decode()
            parts = line[3:].split(b" ")
            out.append((kind, parts[0].decode(), int(parts[1])))
        return out

    # ── stats ───────────────────────────────────────────────────────────
    def stats(self) -> Stats:
        line, _ = _split_first_line(self._send(b"STATS\r\n"))
        # "+OK capacity=N tail=N queue_count=N queue_bytes=N kv_count=N"
        fields = {}
        for tok in line[4:].split(b" "):
            if b"=" in tok:
                k, v = tok.split(b"=", 1)
                fields[k.decode()] = int(v)
        return Stats(
            capacity=fields["capacity"],
            tail=fields["tail"],
            queue_count=fields["queue_count"],
            queue_bytes=fields["queue_bytes"],
            kv_count=fields["kv_count"],
        )

#!/usr/bin/env python3
# Regression tests for the Potluck fork's own changes (CHANGELOG_FOR_POTLUCK.md): parallel upload to RPC workers,
# the two loader race fixes and direct file load. Every case starts real ggml-rpc-server workers and a llama-server
# host on 127.0.0.1 (ports 51000-60999) and checks the outputs, log tokens and exit codes that Potluck relies on.
# Registered with ctest under the label "potluck" (tests/potluck/CMakeLists.txt); one case per run:
#
#   potluck_tests.py --server BIN --rpc-server BIN --seek-stall LIB --work DIR CASE
#
# The test model is generated (make_model.py) unless POTLUCK_TEST_MODEL names a real GGUF model for a heavier run.
# Linux only (SIGSTOP, LD_PRELOAD, symlinks).

from __future__ import annotations

import argparse
import collections
import json
import os
import random
import re
import shutil
import signal
import socket
import struct
import subprocess
import sys
import threading
import time
import urllib.error
import urllib.request
from pathlib import Path
from typing import Callable

HERE = Path(__file__).resolve().parent

# RPC wire constants (ggml/src/ggml-rpc/ggml-rpc.cpp). They are written out here on purpose: if a sync moves them,
# these tests fail like a worker of the previous build would.
CMD_ALLOC_BUFFER = 0
CMD_SET_TENSOR = 6
CMD_GRAPH_COMPUTE = 10
CMD_GRAPH_RECOMPUTE = 16
CMD_SET_TENSOR_HASH = 7
CMD_HELLO = 14
CMD_SET_TENSOR_2D = 18
CMD_SET_TENSOR_FILE = 24
CMD_SUPPORTS_OP = 23
CMD_FILE_IDENTITY = 25
CMD_SET_TENSOR_DELTA = 26
TENSOR_DATA_CMDS = {CMD_SET_TENSOR, CMD_SET_TENSOR_HASH, CMD_SET_TENSOR_2D, CMD_SET_TENSOR_DELTA}
RPC_CONN_CAPS_SIZE = 24
# rpc_tensor.name: offset and size inside the packed struct (GGML_MAX_SRC 10, GGML_MAX_OP_PARAMS 64, GGML_MAX_NAME 64);
# the requests in TENSOR_DATA_CMDS start with an rpc_tensor
RPC_TENSOR_NAME_OFFSET = 228
RPC_TENSOR_NAME_SIZE = 64
# rpc_tensor ends with use_count (i32) after the name; then offset u64, size u64, n_runs u32, mode u32
DELTA_REQ_TAIL = 28
FLAG_SET_TENSOR_FILE = 1 << 6
FLAG_FILE_LOAD_TOTALS = 1 << 5
FLAG_FORK_V1 = 1 << 7
FLAG_SET_TENSOR_DELTA = 1 << 4
REASON_OK, REASON_REFUSED, REASON_SIZE_MISMATCH, REASON_DIGEST_MISMATCH = 0, 1, 2, 3

PROMPT = [1, 300, 301, 302, 303, 304, 305, 306]
N_PREDICT = 16
MiB = 1024 * 1024

RE_DONE = re.compile(r"\[file_load\] done bytes=(\d+) total=(\d+) tensors=(\d+) tensors_total=(\d+) elapsed_ms=\d+(?: digest=([0-9a-f]{16}))?")
RE_REQUIRED = re.compile(r"^rpc_file_load_required: endpoint=(\S+) file=(\S+) reason=(\w+)", re.M)
RE_TIMEOUT = re.compile(r"rpc_file_load_timeout: endpoint=(\S+) command=(\w+) timeout_s=(\d+)")


class TestFailure(Exception):
    pass


def check(cond: bool, msg: str) -> None:
    if not cond:
        raise TestFailure(msg)


def recv_exact(sock: socket.socket, n: int) -> bytes | None:
    buf = bytearray()
    while len(buf) < n:
        chunk = sock.recv(n - len(buf))
        if not chunk:
            return None
        buf += chunk
    return bytes(buf)


# ---------------------------------------------------------------------------------------------------------------
# processes

class Proc:
    # variables of the fork that a test sets explicitly; inherited values are dropped
    SCRUB = ("LLAMA_RPC_FILE_LOAD", "GGML_RPC_FILE_LOAD_TIMEOUT", "GGML_RPC_FILE_LOAD_DIGEST", "LD_PRELOAD", "LLAMA_ARG_RPC")

    def __init__(self, name: str, argv: list[str], log: Path, env: dict[str, str] | None = None):
        self.name = name
        self.log = log
        self.argv = argv
        full_env = {k: v for k, v in os.environ.items() if k not in self.SCRUB}
        full_env.update(env or {})
        self.fh = open(log, "wb")
        self.p = subprocess.Popen(argv, stdout=self.fh, stderr=subprocess.STDOUT, env=full_env, start_new_session=True)
        self.pid = self.p.pid

    def text(self) -> str:
        if not self.fh.closed:
            self.fh.flush()
        return self.log.read_text(errors="replace")

    def alive(self) -> bool:
        return self.p.poll() is None

    def stop(self) -> None:
        if self.alive():
            try:
                os.kill(self.pid, signal.SIGCONT)
                self.p.terminate()
                self.p.wait(timeout=15)
            except subprocess.TimeoutExpired:
                self.p.kill()
                self.p.wait()
            except ProcessLookupError:
                pass
        self.fh.close()


class Harness:
    def __init__(self, args: argparse.Namespace, case: str):
        self.server_bin = args.server
        self.rpc_bin = args.rpc_server
        self.seek_stall = args.seek_stall
        self.fit_bin = args.fit_params
        self.archs_bin = args.archs
        self.user_data_bin = args.user_data
        self.root = Path(args.work).resolve()
        self.dir = self.root / case
        shutil.rmtree(self.dir, ignore_errors=True)
        self.dir.mkdir(parents=True)
        self.procs: list[Proc] = []
        self.proxies: list[Proxy] = []
        self.ports_used: set[int] = set()
        self.n = 0
        env_model = os.environ.get("POTLUCK_TEST_MODEL")
        self.model = Path(env_model).resolve() if env_model else self.root / "potluck-test-model.gguf"

    # ports above 51000 on 127.0.0.1 only
    def port(self) -> int:
        for _ in range(500):
            p = random.randint(51000, 60999)
            if p in self.ports_used:
                continue
            s = socket.socket()
            try:
                s.bind(("127.0.0.1", p))
            except OSError:
                continue
            finally:
                s.close()
            self.ports_used.add(p)
            return p
        raise RuntimeError("no free port")

    def logpath(self, name: str) -> Path:
        self.n += 1
        return self.dir / f"{self.n:02d}-{name}.log"

    def cleanup(self) -> None:
        for p in reversed(self.procs):
            p.stop()
        for x in self.proxies:
            x.close()

    def dump_logs(self) -> None:
        for p in self.procs:
            print(f"----- {p.name}: {' '.join(p.argv)}")
            lines = p.text().splitlines()
            for line in lines[-60:]:
                print("  " + line)

    # ---- workers

    def worker(self, model_dir: Path | None = None, env: dict[str, str] | None = None, name: str = "worker") -> "Worker":
        port = self.port()
        argv = [self.rpc_bin, "-H", "127.0.0.1", "-p", str(port), "-t", "2"]
        if model_dir is not None:
            argv += ["-m", str(model_dir)]
        proc = Proc(name, argv, self.logpath(name), env)
        self.procs.append(proc)
        deadline = time.time() + 30
        while time.time() < deadline:
            check(proc.alive(), f"{name} exited at start:\n{proc.text()}")
            try:
                socket.create_connection(("127.0.0.1", port), timeout=1).close()
                break
            except OSError:
                time.sleep(0.05)
        else:
            raise TestFailure(f"{name} did not listen on {port}")
        return Worker(proc, port)

    def proxy(self, w: "Worker", **kw) -> "Proxy":
        x = Proxy(self.port(), w.port, **kw)
        self.proxies.append(x)
        return x

    # ---- host

    def host(self, endpoints: list[int], env: dict[str, str] | None = None, extra: list[str] | None = None,
             name: str = "host", preload: str | None = None, model: Path | None = None) -> "Host":
        port = self.port()
        argv = [self.server_bin, "-m", str(model or self.model), "--host", "127.0.0.1", "--port", str(port),
                "-c", "256", "-np", "1", "-t", "2", "-ngl", "99", "-fit", "off", "--no-webui", "-lv", "4"]
        if endpoints:
            argv += ["--rpc", ",".join(f"127.0.0.1:{p}" for p in endpoints), "-ts", ",".join("1" for _ in endpoints)]
        argv += extra or []
        full_env = dict(env or {})
        if preload:
            full_env["LD_PRELOAD"] = preload
        proc = Proc(name, argv, self.logpath(name), full_env)
        self.procs.append(proc)
        return Host(proc, port)


class Worker:
    def __init__(self, proc: Proc, port: int):
        self.proc = proc
        self.port = port

    def done_lines(self) -> list[tuple[int, int, int, int, str | None]]:
        return [(int(m[0]), int(m[1]), int(m[2]), int(m[3]), m[4] or None) for m in RE_DONE.findall(self.proc.text())]


class Host:
    def __init__(self, proc: Proc, port: int):
        self.proc = proc
        self.port = port

    def wait_ready(self, timeout: float = 300) -> None:
        deadline = time.time() + timeout
        while time.time() < deadline:
            if not self.proc.alive():
                raise TestFailure(f"llama-server exited with {self.proc.p.returncode} before it was ready")
            try:
                with urllib.request.urlopen(f"http://127.0.0.1:{self.port}/health", timeout=2) as r:
                    if r.status == 200:
                        return
            except (urllib.error.URLError, OSError):
                pass
            time.sleep(0.2)
        raise TestFailure("llama-server was not ready in time")

    def wait_exit(self, timeout: float = 120) -> int:
        """For a load that must fail: the exit code, or a failure as soon as the server is ready instead."""
        deadline = time.time() + timeout
        while time.time() < deadline:
            rc = self.proc.p.poll()
            if rc is not None:
                return rc
            try:
                with urllib.request.urlopen(f"http://127.0.0.1:{self.port}/health", timeout=2) as r:
                    if r.status == 200:
                        raise TestFailure("llama-server loaded the model; the load should have failed")
            except (urllib.error.URLError, OSError):
                pass
            time.sleep(0.2)
        raise TestFailure("llama-server did not exit in time")

    def complete(self, prompt: list[int] | None = None, n_predict: int = N_PREDICT) -> dict:
        body = {"prompt": prompt or PROMPT, "n_predict": n_predict, "temperature": 0, "seed": 42, "cache_prompt": False,
                "n_probs": 4, "return_tokens": True}
        req = urllib.request.Request(f"http://127.0.0.1:{self.port}/completion", data=json.dumps(body).encode(),
                                     headers={"Content-Type": "application/json"})
        with urllib.request.urlopen(req, timeout=300) as r:
            res = json.load(r)
        return {"tokens": res.get("tokens"), "content": res.get("content"),
                "probs": res.get("completion_probabilities")}

    def stop(self) -> None:
        self.proc.stop()


# ---------------------------------------------------------------------------------------------------------------
# a TCP proxy in front of a worker that parses the client's RPC requests (| cmd u8 | size u64 | data |)

class Proxy:
    def __init__(self, port: int, target: int, hold_after: int | None = None, on_cmd: Callable[[int], None] | None = None):
        self.port = port
        self.target = target
        self.hold_after = hold_after
        self.on_cmd = on_cmd
        self.lock = threading.Lock()
        self.frames: collections.Counter[int] = collections.Counter()
        self.tensor_bytes = 0
        # every byte through the proxy: requests (client to worker) and responses (worker to client)
        self.bytes_c2s = 0
        self.bytes_s2c = 0
        # SET_TENSOR_DELTA requests by mode (0 patch, 1 base, 2 base after dropping all regions)
        self.delta_modes: collections.Counter[int] = collections.Counter()
        self.delta_log: list[tuple[str, int, int, int]] = []  # first requests: (tensor, size, n_runs, mode)
        # model weights (tensor names ending in ".weight") whose data went over this connection; graph inputs that
        # the scheduler copies to a worker before a computation are not weights
        self.weight_uploads: list[str] = []
        self.held = threading.Event()
        self.release = threading.Event()
        self.socks: list[socket.socket] = []
        self.ls = socket.socket()
        self.ls.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
        # a small receive buffer, so a held connection stops the sender soon
        self.ls.setsockopt(socket.SOL_SOCKET, socket.SO_RCVBUF, 64 * 1024)
        self.ls.bind(("127.0.0.1", port))
        self.ls.listen(8)
        threading.Thread(target=self._accept, daemon=True).start()

    def close(self) -> None:
        self.release.set()
        for s in [self.ls] + self.socks:
            try:
                s.close()
            except OSError:
                pass

    def _accept(self) -> None:
        while True:
            try:
                c, _ = self.ls.accept()
            except OSError:
                return
            try:
                u = socket.create_connection(("127.0.0.1", self.target))
            except OSError:
                c.close()
                continue
            for s in (c, u):
                s.setsockopt(socket.IPPROTO_TCP, socket.TCP_NODELAY, 1)
            self.socks += [c, u]
            threading.Thread(target=self._c2s, args=(c, u), daemon=True).start()
            threading.Thread(target=self._s2c, args=(u, c), daemon=True).start()

    @staticmethod
    def _shut(*socks: socket.socket) -> None:
        for s in socks:
            try:
                s.shutdown(socket.SHUT_RDWR)
            except OSError:
                pass

    def _s2c(self, u: socket.socket, c: socket.socket) -> None:
        try:
            while True:
                data = u.recv(1 << 16)
                if not data:
                    break
                with self.lock:
                    self.bytes_s2c += len(data)
                c.sendall(data)
        except OSError:
            pass
        self._shut(u, c)

    def _c2s(self, c: socket.socket, u: socket.socket) -> None:
        try:
            while True:
                hdr = recv_exact(c, 9)
                if hdr is None:
                    break
                cmd, size = struct.unpack("<BQ", hdr)
                if self.on_cmd:
                    self.on_cmd(cmd)
                with self.lock:
                    self.frames[cmd] += 1
                    self.bytes_c2s += 9 + size
                u.sendall(hdr)
                left = size
                if cmd in TENSOR_DATA_CMDS and size >= RPC_TENSOR_NAME_OFFSET + RPC_TENSOR_NAME_SIZE:
                    head = recv_exact(c, RPC_TENSOR_NAME_OFFSET + RPC_TENSOR_NAME_SIZE)
                    if head is None:
                        raise OSError("client closed mid-request")
                    name = head[RPC_TENSOR_NAME_OFFSET:].split(b"\0")[0].decode(errors="replace")
                    if name.endswith(".weight"):
                        with self.lock:
                            self.weight_uploads.append(name)
                    u.sendall(head)
                    left -= len(head)
                    if cmd == CMD_SET_TENSOR_DELTA and left >= DELTA_REQ_TAIL:
                        # | rpc_tensor (use_count i32 last) | offset u64 | size u64 | n_runs u32 | mode u32 |
                        tail = recv_exact(c, DELTA_REQ_TAIL)
                        if tail is None:
                            raise OSError("client closed mid-request")
                        with self.lock:
                            fields = struct.unpack("<4xQQII", tail)
                            self.delta_modes[fields[3]] += 1
                            if len(self.delta_log) < 12:
                                self.delta_log.append((name, fields[1], fields[2], fields[3]))
                        u.sendall(tail)
                        left -= len(tail)
                while left > 0:
                    if cmd in TENSOR_DATA_CMDS and self.hold_after is not None and self.tensor_bytes >= self.hold_after:
                        self.held.set()
                        self.release.wait()
                    data = c.recv(min(left, 1 << 16))
                    if not data:
                        raise OSError("client closed mid-request")
                    u.sendall(data)
                    left -= len(data)
                    if cmd in TENSOR_DATA_CMDS:
                        with self.lock:
                            self.tensor_bytes += len(data)
        except OSError:
            pass
        self._shut(c, u)

    def weights_sent(self) -> list[str]:
        with self.lock:
            return list(self.weight_uploads)

    def count(self, cmd: int) -> int:
        with self.lock:
            return self.frames[cmd]


# ---------------------------------------------------------------------------------------------------------------
# raw RPC client and the file identity digest (rpc_file_digest), for the wire level cases

FNV_BASIS = 0xcbf29ce484222325
FNV_PRIME = 0x100000001b3
MASK64 = (1 << 64) - 1


def fnv1a(data: bytes, h: int = FNV_BASIS) -> int:
    for b in data:
        h = ((h ^ b) * FNV_PRIME) & MASK64
    return h


def gguf_data_offset(path: Path) -> int:
    sys.path.insert(0, str(HERE.parents[1] / "gguf-py"))
    import gguf  # noqa: E402
    return int(gguf.GGUFReader(str(path)).data_offset)


def file_digest(path: Path, head_size: int) -> int:
    size = path.stat().st_size
    h = fnv1a(struct.pack("<Q", size))
    h = fnv1a(struct.pack("<Q", head_size), h)
    with open(path, "rb") as f:
        h = fnv1a(f.read(head_size), h)
        block = min(size, 64 * 1024)
        for i in range(64):
            f.seek((size - block) * i // 63)
            h = fnv1a(f.read(block), h)
    return h


class RawRpc:
    def __init__(self, port: int):
        self.s = socket.create_connection(("127.0.0.1", port), timeout=30)

    def call(self, cmd: int, payload: bytes, rsp_size: int) -> bytes | None:
        self.s.sendall(struct.pack("<BQ", cmd, len(payload)) + payload)
        hdr = recv_exact(self.s, 8)
        if hdr is None:
            return None
        (n,) = struct.unpack("<Q", hdr)
        check(n == rsp_size, f"command {cmd}: response of {n} bytes, expected {rsp_size}")
        return recv_exact(self.s, n)

    def hello(self) -> tuple[int, int, int, int]:
        rsp = self.call(CMD_HELLO, bytes(RPC_CONN_CAPS_SIZE), 4 + RPC_CONN_CAPS_SIZE)
        check(rsp is not None, "no HELLO response")
        return rsp[0], rsp[1], rsp[2], rsp[3]

    def file_identity(self, path: bytes, file_size: int, head_size: int, digest: int,
                      totals: tuple[int, int] | None = (1, 1)) -> tuple[int, int, int | None] | None:
        req = struct.pack("<QQQI", file_size, head_size, digest, len(path)) + path
        if totals is not None:
            rsp = self.call(CMD_FILE_IDENTITY, req + struct.pack("<QQ", *totals), 10)
            return None if rsp is None else struct.unpack("<BQB", rsp)
        rsp = self.call(CMD_FILE_IDENTITY, req, 9)
        return None if rsp is None else struct.unpack("<BQ", rsp) + (None,)


# ---------------------------------------------------------------------------------------------------------------
# shared steps

def reference(h: Harness) -> dict:
    ref = json.loads((h.root / "reference.json").read_text())
    check(ref["model"] == str(h.model) and ref["size"] == h.model.stat().st_size,
          "reference.json is for another model; run the reference case first")
    return ref["output"]


def model_dir_with_copy(h: Harness, name: str) -> Path:
    d = h.dir / name
    d.mkdir()
    try:
        os.link(h.model, d / h.model.name)
    except OSError:
        shutil.copyfile(h.model, d / h.model.name)
    return d


def mismatched_dir(h: Harness, name: str) -> Path:
    # same file name and size, one byte changed inside a block the identity check samples (block 32 of 64)
    d = h.dir / name
    d.mkdir()
    dst = d / h.model.name
    shutil.copyfile(h.model, dst)
    size = dst.stat().st_size
    off = (size - 64 * 1024) * 32 // 63 + 1000
    check(off > gguf_data_offset(h.model), "test model too small for the mismatch case")
    with open(dst, "r+b") as f:
        f.seek(off)
        b = f.read(1)
        f.seek(off)
        f.write(bytes([b[0] ^ 0xff]))
    return d


def load_and_compare(h: Harness, endpoints: list[int], ref: dict, env: dict[str, str], extra: list[str] | None = None,
                     preload: str | None = None, name: str = "host") -> Host:
    host = h.host(endpoints, env=env, extra=extra, preload=preload, name=name)
    host.wait_ready()
    out = host.complete()
    check(out == ref, f"{name}: output differs from the local reference\n  got: {out['tokens']}\n  ref: {ref['tokens']}")
    return host


def expect_required_failure(h: Harness, host: Host, endpoint: int, reason: str) -> None:
    rc = host.wait_exit()
    log = host.proc.text()
    lines = RE_REQUIRED.findall(log)
    check(rc == 1, f"llama-server exit code {rc}, expected 1")
    check(len(lines) == 1, f"expected one rpc_file_load_required line, got {lines}")
    ep, path, why = lines[0]
    check(ep == f"127.0.0.1:{endpoint}", f"rpc_file_load_required names endpoint {ep}, expected 127.0.0.1:{endpoint}")
    check(path == str(h.model), f"rpc_file_load_required names file {path}, expected {h.model}")
    check(why == reason, f"reason={why}, expected reason={reason}")


# ---------------------------------------------------------------------------------------------------------------
# cases

CASES: dict[str, Callable[[Harness], None]] = {}


def case(name: str):
    def reg(fn):
        CASES[name] = fn
        return fn
    return reg


@case("model")
def c_model(h: Harness) -> None:
    """Generates the test model (skipped when POTLUCK_TEST_MODEL is set)."""
    if os.environ.get("POTLUCK_TEST_MODEL"):
        check(h.model.is_file(), f"POTLUCK_TEST_MODEL={h.model} is not a file")
        return
    subprocess.run([sys.executable, str(HERE / "make_model.py"), str(h.model)], check=True)


@case("reference")
def c_reference(h: Harness) -> None:
    """The model run on the CPU alone, without RPC: the output every other case must reproduce."""
    host = h.host([], name="local")
    host.wait_ready()
    out = host.complete()
    out2 = host.complete()
    check(out == out2, "local output differs between two requests")
    check(out["tokens"] and len(out["tokens"]) == N_PREDICT, f"unexpected local output {out}")
    (h.root / "reference.json").write_text(json.dumps({"model": str(h.model), "size": h.model.stat().st_size, "output": out}))
    print("reference tokens:", out["tokens"])


@case("rpc-hello-flags")
def c_hello_flags(h: Harness) -> None:
    """HELLO: version 11.0, bits 1<<6 and 1<<5 set only with --model-dir, the retired 1<<7 never."""
    with_dir = h.worker(model_dir_with_copy(h, "models"), name="worker-dir")
    without = h.worker(name="worker-plain")
    major, minor, _, flags = RawRpc(with_dir.port).hello()
    check((major, minor) == (11, 0), f"protocol {major}.{minor}, expected 11.0")
    check(flags & (FLAG_SET_TENSOR_FILE | FLAG_FILE_LOAD_TOTALS | FLAG_FORK_V1) == FLAG_SET_TENSOR_FILE | FLAG_FILE_LOAD_TOTALS,
          f"flags {flags:#04x} with --model-dir, expected bits 0x40 and 0x20 and not 0x80")
    check(flags & FLAG_SET_TENSOR_DELTA, f"flags {flags:#04x} with --model-dir, expected bit 0x10 (SET_TENSOR_DELTA)")
    _, _, _, flags = RawRpc(without.port).hello()
    check(flags & 0xe0 == 0, f"flags {flags:#04x} without --model-dir, expected none of 0xe0")
    check(flags & FLAG_SET_TENSOR_DELTA, f"flags {flags:#04x} without --model-dir, expected bit 0x10 (SET_TENSOR_DELTA)")


@case("rpc-path-confinement")
def c_path_confinement(h: Harness) -> None:
    """FILE_IDENTITY path rules: only trailing components looked up inside --model-dir; '..', '.', empty and NUL
    paths refused; symlinks resolved before the containment check; refusals keep the connection; reason codes."""
    d = model_dir_with_copy(h, "models")
    (d / "sub").mkdir()
    outside = h.dir / "outside"
    outside.mkdir()
    shutil.copyfile(h.model, outside / "escape.gguf")
    os.symlink(outside / "escape.gguf", d / "escape.gguf")
    os.symlink(d / h.model.name, d / "inside-link.gguf")
    w = h.worker(d)
    name = h.model.name.encode()
    size = h.model.stat().st_size
    head = gguf_data_offset(h.model)
    digest = file_digest(h.model, head)

    rpc = RawRpc(w.port)
    rpc.hello()
    cases = [
        (name, True, "plain file name"),
        (b"/mnt/elsewhere/" + name, True, "absolute client path, trailing component found inside the folder"),
        (b"inside-link.gguf", True, "symlink to a file inside the folder"),
        (b"", False, "empty path"),
        (b"sub/../" + name, False, "'..' component, even though it resolves inside the folder"),
        (b"../" + d.name.encode() + b"/" + name, False, "'..' component leading out"),
        (b"/mnt/./" + name, False, "'.' component"),
        (name + b"/", False, "trailing separator (empty component)"),
        (name + b"\0.txt", False, "NUL byte"),
        (b"escape.gguf", False, "symlink to a file outside the folder"),
        (str(outside / "escape.gguf").encode(), False, "absolute path of the outside file"),
        (b"/etc/passwd", False, "file not inside the folder"),
        (b"sub", False, "a directory"),
    ]
    for path, ok, what in cases:
        r = rpc.file_identity(path, size, head, digest)
        check(r is not None, f"{what}: connection closed")
        result, _, reason = r
        if ok:
            check(result == 1 and reason == REASON_OK, f"{what} ({path!r}): expected accepted, got result={result} reason={reason}")
        else:
            check(result == 0 and reason == REASON_REFUSED, f"{what} ({path!r}): expected refused, got result={result} reason={reason}")
    r = rpc.file_identity(name, size + 1, head, digest)
    check(r is not None and r[0] == 0 and r[2] == REASON_SIZE_MISMATCH, f"size mismatch: {r}")
    r = rpc.file_identity(name, size, head, digest ^ 1)
    check(r is not None and r[0] == 0 and r[2] == REASON_DIGEST_MISMATCH and r[1] == digest,
          f"digest mismatch: {r}, the worker must answer reason 3 and its own digest {digest:016x}")
    r = rpc.file_identity(name, size, head, digest, totals=None)
    check(r is not None and r[0] == 1 and r[1] == digest, f"plain (second-version) request: {r}")
    # a malformed request (path_len beyond the message) closes the connection
    bad = struct.pack("<QQQI", size, head, digest, 100) + name
    rpc.s.sendall(struct.pack("<BQ", CMD_FILE_IDENTITY, len(bad)) + bad)
    check(recv_exact(rpc.s, 1) is None, "malformed FILE_IDENTITY did not close the connection")
    check(w.proc.alive(), "worker died")
    log = w.proc.text()
    check("\0" not in log, "the worker logged a NUL byte from a client path")


def parallel_concurrency(h: Harness, load_mode: str) -> None:
    ref = reference(h)
    workers = [h.worker(name=f"worker{i}") for i in range(3)]
    hold = 1 * MiB
    proxies = [h.proxy(w, hold_after=hold) for w in workers]
    host = h.host([x.port for x in proxies], env={"LLAMA_RPC_FILE_LOAD": "0"}, extra=["-lm", load_mode])
    deadline = time.time() + 60
    while time.time() < deadline and not all(x.held.is_set() for x in proxies):
        check(host.proc.alive(), "llama-server exited during the load")
        time.sleep(0.05)
    held = [x.held.is_set() for x in proxies]
    sent = [x.tensor_bytes for x in proxies]
    for x in proxies:
        x.release.set()
    check(all(held), f"not every worker received tensor data while the others were held (held={held}, bytes={sent}): "
                     f"the host sends the workers' shares one after another")
    host.wait_ready()
    out = host.complete()
    check(out == ref, f"output differs from the local reference\n  got: {out['tokens']}\n  ref: {ref['tokens']}")


@case("parallel-upload-concurrent-mmap")
def c_parallel_concurrent_mmap(h: Harness) -> None:
    """Change 1, mmap path: every worker receives tensor data while the others' connections are held."""
    parallel_concurrency(h, "mmap")


@case("parallel-upload-concurrent-no-mmap")
def c_parallel_concurrent_nommap(h: Harness) -> None:
    """Change 1, load without mmap (one thread per context, blocking sends): same check."""
    parallel_concurrency(h, "none")


@case("parallel-upload-final-progress")
def c_parallel_final_progress(h: Harness) -> None:
    """Change 1 follow-up: the final cleanup (unmap, last progress callback) runs only in the last load_all_data call to
    finish, after it drained its own async uploads. One worker's connection is held after 1 MiB, so its loader thread
    has queued its tensors but cannot drain them: while it is held the other contexts finish, no
    'load_progress: fraction=1.00' is logged, and every RPC buffer took the async path (its device's own buffer type).
    After the release: 1.00 exactly once, after the last context finished; output identical."""
    ref = reference(h)
    workers = [h.worker(name=f"worker{i}") for i in range(3)]
    proxies = [h.proxy(workers[0], hold_after=1 * MiB)] + [h.proxy(w) for w in workers[1:]]
    host = h.host([x.port for x in proxies], env={"LLAMA_RPC_FILE_LOAD": "0"}, extra=["-lm", "mmap"])
    done_mark = "context load completed"
    deadline = time.time() + 60
    while time.time() < deadline:
        check(host.proc.alive(), "llama-server exited during the load")
        log = host.proc.text()
        n_rpc = log.count("async RPC upload enabled")
        # the host CPU context and two RPC contexts finish; the held one cannot
        if proxies[0].held.is_set() and log.count(done_mark) >= n_rpc and n_rpc == 3:
            break
        time.sleep(0.05)
    time.sleep(1.0)
    log = host.proc.text()
    held = proxies[0].held.is_set()
    proxies[0].release.set()
    check(held, "the first worker's connection was never held")
    check(log.count("async RPC upload enabled") == 3,
          f"{log.count('async RPC upload enabled')} RPC buffers took the async upload path, expected 3")
    check("load_progress: fraction=1.00" not in log,
          "'load_progress: fraction=1.00' was logged while a worker's uploads were still held: the final cleanup ran "
          "before the last load_all_data call finished")
    host.wait_ready()
    log = host.proc.text()
    check(log.count("load_progress: fraction=1.00") == 1,
          f"'load_progress: fraction=1.00' logged {log.count('load_progress: fraction=1.00')} times, expected once")
    check(log.index("load_progress: fraction=1.00") > log.rindex(done_mark),
          "the final progress line came before the last context finished loading")
    out = host.complete()
    check(out == ref, f"output differs from the local reference\n  got: {out['tokens']}\n  ref: {ref['tokens']}")


@case("parallel-upload-check-tensors")
def c_parallel_check_tensors(h: Harness) -> None:
    """Change 1 follow-up: --check-tensors with mmap validates every tensor on a future that reads the mapping, in every
    loader thread; the unmap must wait for the last one. Three loads with three workers: output identical, final
    progress line once each."""
    ref = reference(h)
    workers = [h.worker(name=f"worker{i}") for i in range(3)]
    for i in range(3):
        host = load_and_compare(h, [w.port for w in workers], ref, {"LLAMA_RPC_FILE_LOAD": "0"},
                                extra=["-lm", "mmap", "--check-tensors"], name=f"host{i}")
        log = host.proc.text()
        check(log.count("load_progress: fraction=1.00") == 1,
              f"load {i}: 'load_progress: fraction=1.00' logged {log.count('load_progress: fraction=1.00')} times")
        host.stop()


@case("parallel-upload-user-data")
def c_parallel_user_data(h: Harness) -> None:
    """Change 1 follow-up: llama_model_init_from_user with the layers on two RPC workers (three contexts, three loader
    threads) and a callback that seeks and reads one shared stream, as mtmd's does: the callback never runs on two
    threads at once, once per tensor, and the logits equal those of the model loaded from the file."""
    check(h.user_data_bin is not None, "--user-data was not given")
    workers = [h.worker(name=f"worker{i}") for i in range(2)]
    log = h.logpath("user-data")
    full_env = {k: v for k, v in os.environ.items() if k not in Proc.SCRUB}
    with open(log, "wb") as out:
        p = subprocess.run([h.user_data_bin, str(h.model), ",".join(f"127.0.0.1:{w.port}" for w in workers)],
                           stdout=out, stderr=subprocess.STDOUT, env=full_env, timeout=600)
    text = log.read_text(errors="replace")
    print("\n".join(ln for ln in text.splitlines() if "callback calls" in ln or "made by" in ln or "FAIL" in ln))
    check(p.returncode == 0 and "\nok" in text,
          f"test-user-tensor-data exited {p.returncode}, see {log}:\n" + "\n".join(text.splitlines()[-40:]))


@case("parallel-upload-output")
def c_parallel_output(h: Harness) -> None:
    """Change 1: three CPU workers, socket upload, output identical to the local run on three loads."""
    ref = reference(h)
    workers = [h.worker(name=f"worker{i}") for i in range(3)]
    for i in range(3):
        host = load_and_compare(h, [w.port for w in workers], ref, {"LLAMA_RPC_FILE_LOAD": "0"}, name=f"host{i}")
        host.stop()


@case("loader-race-no-mmap")
def c_loader_race_nommap(h: Harness) -> None:
    """Change 2, non-mmap race: every seek of the host stalls (LD_PRELOAD), so seek and read that are not one
    locked step read another tensor's bytes. Three loads must all give the reference output."""
    ref = reference(h)
    workers = [h.worker(name=f"worker{i}") for i in range(3)]
    for i in range(3):
        host = load_and_compare(h, [w.port for w in workers], ref, {"LLAMA_RPC_FILE_LOAD": "0"},
                                extra=["-lm", "none"], preload=h.seek_stall, name=f"host{i}")
        host.stop()
        check("potluck-seek-stall: active" in host.proc.text(), "the seek stall library was not loaded")


@case("loader-race-mmap")
def c_loader_race_mmap(h: Harness) -> None:
    """Change 2, mmap race (unlocked lookup of the async upload table): five loads with three workers must all
    give the reference output. Without ThreadSanitizer this only catches a race that corrupts or crashes."""
    ref = reference(h)
    workers = [h.worker(name=f"worker{i}") for i in range(3)]
    for i in range(5):
        host = load_and_compare(h, [w.port for w in workers], ref, {"LLAMA_RPC_FILE_LOAD": "0"},
                                extra=["-lm", "mmap"], name=f"host{i}")
        host.stop()


@case("file-load-required")
def c_file_load_required(h: Harness) -> None:
    """Changes 3-4, required mode: every worker reads its whole share itself, no tensor data on the sockets,
    final load_progress line exactly once, output identical to the local run."""
    ref = reference(h)
    d = model_dir_with_copy(h, "models")
    workers = [h.worker(d, name=f"worker{i}") for i in range(3)]
    proxies = [h.proxy(w) for w in workers]
    host = load_and_compare(h, [x.port for x in proxies], ref, {"LLAMA_RPC_FILE_LOAD": "required"})
    log = host.proc.text()
    check(log.count("load_progress: fraction=1.00") == 1,
          f"'load_progress: fraction=1.00' logged {log.count('load_progress: fraction=1.00')} times, expected once")
    check("load_progress: fraction=" in log.split("load_progress: fraction=1.00")[0], "no load_progress line before the final one")
    check(not RE_REQUIRED.search(log), "rpc_file_load_required in a successful load")
    for i, (w, x) in enumerate(zip(workers, proxies)):
        done = w.done_lines()
        check(len(done) == 1, f"worker{i}: expected one '[file_load] done' line, got {done}")
        b, total, t, t_total, _ = done[0]
        check(t > 0 and t == t_total and b == total, f"worker{i}: done bytes={b} total={total} tensors={t} tensors_total={t_total}")
        check(x.frames[CMD_FILE_IDENTITY] == 1, f"worker{i}: {x.frames[CMD_FILE_IDENTITY]} FILE_IDENTITY requests")
        check(x.frames[CMD_SET_TENSOR_FILE] == t, f"worker{i}: {x.frames[CMD_SET_TENSOR_FILE]} SET_TENSOR_FILE requests, {t} tensors loaded")
        check(not x.weights_sent(), f"worker{i}: weights sent over the socket: {x.weights_sent()[:5]}")


@case("file-load-no-capability")
def c_no_capability(h: Harness) -> None:
    """Required mode, a worker without --model-dir: reason=no_capability, exit 1, no buffer allocated and no tensor data sent."""
    d = model_dir_with_copy(h, "models")
    good = h.worker(d, name="worker-dir")
    plain = h.worker(name="worker-plain")
    xg, xp = h.proxy(good), h.proxy(plain)
    host = h.host([xg.port, xp.port], env={"LLAMA_RPC_FILE_LOAD": "required"})
    expect_required_failure(h, host, xp.port, "no_capability")
    for x in (xg, xp):
        check(x.frames[CMD_ALLOC_BUFFER] == 0, "a buffer was allocated before the capability check failed")
        check(sum(x.frames[c] for c in TENSOR_DATA_CMDS | {CMD_SET_TENSOR_FILE}) == 0, "tensor data was sent")


def required_identity_failure(h: Harness, bad_dir: Path, reason: str) -> None:
    good = h.worker(model_dir_with_copy(h, "models"), name="worker-good")
    bad = h.worker(bad_dir, name="worker-bad")
    xg, xb = h.proxy(good), h.proxy(bad)
    host = h.host([xg.port, xb.port], env={"LLAMA_RPC_FILE_LOAD": "required"})
    expect_required_failure(h, host, xb.port, reason)
    for x in (xg, xb):
        check(sum(x.frames[c] for c in TENSOR_DATA_CMDS | {CMD_SET_TENSOR_FILE}) == 0, "tensor data was sent or requested")


@case("file-load-refused")
def c_refused(h: Harness) -> None:
    """Required mode, the file is not inside the worker's --model-dir: reason=refused, exit 1, no tensor data sent."""
    empty = h.dir / "empty"
    empty.mkdir()
    required_identity_failure(h, empty, "refused")


@case("file-load-identity-mismatch")
def c_identity_mismatch(h: Harness) -> None:
    """Required mode, same name and size but different sampled content: reason=identity_mismatch, exit 1."""
    required_identity_failure(h, mismatched_dir(h, "mismatch"), "identity_mismatch")


@case("file-load-fallback")
def c_fallback(h: Harness) -> None:
    """Default mode: a matching worker reads its share itself; a mismatching one and one without --model-dir get
    theirs over the socket; the output is still identical to the local run."""
    ref = reference(h)
    ok = h.worker(model_dir_with_copy(h, "models"), name="worker-ok")
    mism = h.worker(mismatched_dir(h, "mismatch"), name="worker-mismatch")
    plain = h.worker(name="worker-plain")
    xo, xm, xp = h.proxy(ok), h.proxy(mism), h.proxy(plain)
    host = load_and_compare(h, [xo.port, xm.port, xp.port], ref, {})
    log = host.proc.text()
    check(not RE_REQUIRED.search(log), "rpc_file_load_required outside required mode")
    check(re.search(rf"127\.0\.0\.1:{xm.port}: reason=identity_mismatch, uploading", log) is not None,
          "no fallback warning for the mismatching worker")
    check(xo.frames[CMD_SET_TENSOR_FILE] > 0 and not xo.weights_sent(), "the matching worker did not read its whole share itself")
    for name, x in (("mismatching", xm), ("plain", xp)):
        check(x.frames[CMD_SET_TENSOR_FILE] == 0 and len(x.weights_sent()) > 0, f"the {name} worker did not get its share over the socket")
    check(len(ok.done_lines()) == 1 and not mism.done_lines() and not plain.done_lines(), "unexpected [file_load] done lines")


@case("file-load-timeout")
def c_timeout(h: Harness) -> None:
    """A worker stopped with SIGSTOP when the file identity check, then the first file read, reaches it: the host
    aborts with rpc_file_load_timeout after GGML_RPC_FILE_LOAD_TIMEOUT (2 s) plus 1 s per 8 MiB."""
    d = model_dir_with_copy(h, "models")
    head = gguf_data_offset(h.model)
    for stall_cmd, name in ((CMD_FILE_IDENTITY, "FILE_IDENTITY"), (CMD_SET_TENSOR_FILE, "SET_TENSOR_FILE")):
        other = h.worker(d, name=f"worker-ok-{name}")
        stalled = h.worker(d, name=f"worker-stalled-{name}")
        stopped_at: list[float] = []

        def on_cmd(cmd: int, pid: int = stalled.proc.pid, want: int = stall_cmd) -> None:
            if cmd == want and not stopped_at:
                os.kill(pid, signal.SIGSTOP)
                stopped_at.append(time.time())

        xo, xs = h.proxy(other), h.proxy(stalled, on_cmd=on_cmd)
        host = h.host([xo.port, xs.port], env={"LLAMA_RPC_FILE_LOAD": "required", "GGML_RPC_FILE_LOAD_TIMEOUT": "2"},
                      name=f"host-{name}")
        rc = host.wait_exit(timeout=60)
        elapsed = time.time() - stopped_at[0] if stopped_at else -1
        os.kill(stalled.proc.pid, signal.SIGCONT)
        check(bool(stopped_at), f"{name} never reached the worker")
        check(rc == -signal.SIGABRT, f"{name}: llama-server exit {rc}, expected SIGABRT")
        m = RE_TIMEOUT.findall(host.proc.text())
        check(len(m) == 1, f"{name}: expected one rpc_file_load_timeout line, got {m}")
        ep, cmd, timeout_s = m[0]
        check(ep == f"127.0.0.1:{xs.port}" and cmd == name, f"rpc_file_load_timeout names {ep} {cmd}")
        want = 2 + (head + 4 * MiB) // (8 * MiB) if stall_cmd == CMD_FILE_IDENTITY else None
        check(want is None or int(timeout_s) == want, f"{name}: timeout_s={timeout_s}, expected {want}")
        # the host counts from its send, slightly before the proxy saw the request
        check(int(timeout_s) - 0.5 <= elapsed < int(timeout_s) + 30, f"{name}: aborted {elapsed:.1f} s after the stall, timeout_s={timeout_s}")


@case("file-load-digest")
def c_digest(h: Harness) -> None:
    """GGML_RPC_FILE_LOAD_DIGEST=1: the same share gives the same digest on a second load and on another worker
    (the first two workers swap shares on the third load); different shares give different digests."""
    ref = reference(h)
    d = model_dir_with_copy(h, "models")
    workers = [h.worker(d, env={"GGML_RPC_FILE_LOAD_DIGEST": "1"}, name=f"worker{i}") for i in range(3)]
    a, b, c = workers
    digests = []
    for i, order in enumerate(([a, b, c], [a, b, c], [b, a, c])):
        host = load_and_compare(h, [w.port for w in order], ref, {"LLAMA_RPC_FILE_LOAD": "required"}, name=f"host{i}")
        host.stop()
        got = {}
        for w in workers:
            lines = w.done_lines()
            check(len(lines) == i + 1 and lines[-1][4] is not None, f"load {i}: no digest from worker on {w.port}: {lines}")
            got[w.port] = lines[-1][4]
        digests.append(got)
    d0, d1, d2 = digests
    print("digests:", digests)
    check(d0 == d1, f"digests differ between two identical loads: {d0} vs {d1}")
    check(d2[b.port] == d0[a.port] and d2[a.port] == d0[b.port] and d2[c.port] == d0[c.port],
          f"a worker holding another worker's share reports another digest: {d0} vs {d2}")
    check(len(set(d0.values())) == 3, f"different shares gave equal digests: {d0}")


@case("rpc-supports-op-batched")
def c_supports_op_batched(h: Harness) -> None:
    """Change 10: a prompt of a new length (a new ubatch shape, so a new graph) costs at most one batched SUPPORTS_OP
    request per worker, not one blocking request per node; a length seen before costs none; output identical."""
    ref = reference(h)
    w = h.worker()
    x = h.proxy(w)
    host = load_and_compare(h, [x.port], ref, {})
    lengths = [5, 11, 17, 29, 41, 11, 29]
    seen: set[int] = set()
    deltas = []
    for n in lengths:
        before = x.count(CMD_SUPPORTS_OP)
        out = host.complete([1] + [300 + i for i in range(n - 1)], n_predict=2)
        check(out["tokens"] and len(out["tokens"]) == 2, f"prompt of {n} tokens: unexpected output {out}")
        d = x.count(CMD_SUPPORTS_OP) - before
        deltas.append((n, d))
        if n in seen:
            check(d == 0, f"prompt of a length seen before ({n}) sent {d} SUPPORTS_OP requests, expected 0")
        else:
            check(d <= 2, f"prompt of a new length ({n}) sent {d} SUPPORTS_OP requests, expected at most 2 "
                          f"(one batched request per new graph)")
        seen.add(n)
    print("SUPPORTS_OP requests per prompt (length, requests):", deltas)
    out = host.complete()
    check(out == ref, f"output differs from the local reference after the new shapes\n  got: {out['tokens']}\n  ref: {ref['tokens']}")


@case("set-tensor-delta")
def c_set_tensor_delta(h: Harness) -> None:
    """Change 11: graph inputs go as SET_TENSOR_DELTA (GGML_RPC_DELTA_MIN_SIZE=0 so that every input of the small
    test model qualifies). Over several requests, which reuse and move the regions, patches are sent and the output
    stays identical to the local run; with a 64-byte cap (GGML_RPC_DELTA_MAX_BYTES) the regions are dropped on both
    sides again and again and the output is still identical; with GGML_RPC_NO_DELTA=1 no delta is sent."""
    ref = reference(h)
    workers = [h.worker(name=f"worker{i}") for i in range(2)]
    proxies = [h.proxy(w) for w in workers]
    host = load_and_compare(h, [x.port for x in proxies], ref, {"GGML_RPC_DELTA_MIN_SIZE": "0"}, name="host-delta")
    for n in (5, 23, 9):
        out = host.complete([1] + [300 + i for i in range(n - 1)], n_predict=4)
        check(out["tokens"] and len(out["tokens"]) == 4, f"prompt of {n} tokens: unexpected output {out}")
    before = sum(x.tensor_bytes for x in proxies)
    out = host.complete()
    sent_delta = sum(x.tensor_bytes for x in proxies) - before
    check(out == ref, f"output differs from the local reference after other prompts\n  got: {out['tokens']}\n  ref: {ref['tokens']}")
    deltas = [x.count(CMD_SET_TENSOR_DELTA) for x in proxies]
    host.stop()
    check(all(d > N_PREDICT for d in deltas), f"SET_TENSOR_DELTA requests per worker {deltas}, expected more than {N_PREDICT}")
    modes = [dict(x.delta_modes) for x in proxies]
    check(all(m.get(0, 0) > 0 for m in modes), f"no patch sent: modes per worker {modes}")
    print("SET_TENSOR_DELTA requests per worker:", deltas, "by mode:", modes)

    # a cap of 64 bytes, under the test model's total: the host drops all regions, on both sides, on every new region (BASE_DROP)
    proxies = [h.proxy(w) for w in workers]
    host = load_and_compare(h, [x.port for x in proxies], ref,
                            {"GGML_RPC_DELTA_MIN_SIZE": "0", "GGML_RPC_DELTA_MAX_BYTES": "64"}, name="host-tiny-cap")
    for n in (5, 23, 9):
        out = host.complete([1] + [300 + i for i in range(n - 1)], n_predict=4)
        check(out["tokens"] and len(out["tokens"]) == 4, f"tiny cap, prompt of {n} tokens: unexpected output {out}")
    out = host.complete()
    host.stop()
    check(out == ref, f"tiny cap: output differs from the local reference\n  got: {out['tokens']}\n  ref: {ref['tokens']}")
    modes = [dict(x.delta_modes) for x in proxies]
    check(all(m.get(2, 0) > 0 for m in modes), f"tiny cap: no BASE_DROP sent: modes per worker {modes}, first requests {proxies[0].delta_log}")
    print("tiny cap, SET_TENSOR_DELTA by mode:", modes)

    proxies = [h.proxy(w) for w in workers]
    host = load_and_compare(h, [x.port for x in proxies], ref, {"GGML_RPC_DELTA_MIN_SIZE": "0", "GGML_RPC_NO_DELTA": "1"},
                            name="host-no-delta")
    before = sum(x.tensor_bytes for x in proxies)
    out = host.complete()
    sent_full = sum(x.tensor_bytes for x in proxies) - before
    host.stop()
    check(out == ref, f"GGML_RPC_NO_DELTA=1: output differs from the local reference")
    deltas = [x.count(CMD_SET_TENSOR_DELTA) for x in proxies]
    check(deltas == [0, 0], f"GGML_RPC_NO_DELTA=1 still sent SET_TENSOR_DELTA {deltas}")
    # the same request: patches must carry fewer bytes than whole inputs (request headers not counted)
    print(f"tensor data bytes for one request: delta {sent_delta}, full {sent_full}")
    check(0 < sent_delta < sent_full, f"tensor data bytes for one request: delta {sent_delta}, full {sent_full}")


@case("kv-pad-graph-reuse")
def c_kv_pad_graph_reuse(h: Harness) -> None:
    """KV padding of 1024 cells (LLAMA_KV_N_PAD): a decode that grows from 8 to about 700 cells sends the worker no more
    whole graphs (GRAPH_COMPUTE) than one that stops at about 200 cells; with upstream's 256 the longer one sends at
    least 2 more (at 256 and 512 cells). Every other decode step is a GRAPH_RECOMPUTE of the kept graph."""
    w = h.worker(name="worker-pad")
    x = h.proxy(w)
    host = h.host([x.port], extra=["-c", "2048"], name="host-pad")
    host.wait_ready()

    def run(n: int) -> tuple[int, int, int]:
        c0, r0 = x.count(CMD_GRAPH_COMPUTE), x.count(CMD_GRAPH_RECOMPUTE)
        body = {"prompt": PROMPT, "n_predict": n, "temperature": 0, "seed": 42, "cache_prompt": False,
                "ignore_eos": True, "return_tokens": True}
        req = urllib.request.Request(f"http://127.0.0.1:{host.port}/completion", data=json.dumps(body).encode(),
                                     headers={"Content-Type": "application/json"})
        with urllib.request.urlopen(req, timeout=600) as r:
            res = json.load(r)
        got = len(res.get("tokens") or [])
        return got, x.count(CMD_GRAPH_COMPUTE) - c0, x.count(CMD_GRAPH_RECOMPUTE) - r0

    short = run(200)
    long = run(700)
    host.stop()
    print(f"tokens, GRAPH_COMPUTE, GRAPH_RECOMPUTE: short {short}, long {long}")
    check(short[0] == 200 and long[0] == 700, f"unexpected token counts: short {short[0]}, long {long[0]}")
    check(long[1] <= short[1], f"the 700-token decode sent {long[1]} whole graphs, the 200-token one {short[1]}: "
                               f"a graph was rebuilt when the used cells crossed 256 or 512")
    check(long[2] >= 690, f"only {long[2]} GRAPH_RECOMPUTE requests in a 700-token decode")


def run_fit(h: Harness, model: Path, args: list[str], name: str, env: dict[str, str] | None = None) -> str:
    """Runs llama-fit-params --fit off with the given arguments and returns its stdout; stderr goes to a log."""
    check(h.fit_bin is not None, "--fit-params was not given")
    argv = [h.fit_bin, "-m", str(model), "-c", "256", "-np", "1", "-t", "2", "--fit", "off"] + args
    log = h.logpath(name)
    full_env = {k: v for k, v in os.environ.items() if k not in Proc.SCRUB}
    full_env.update(env or {})
    with open(log, "wb") as err:
        p = subprocess.run(argv, stdout=subprocess.PIPE, stderr=err, env=full_env, timeout=300)
    check(p.returncode == 0, f"{' '.join(argv)} exited {p.returncode}, see {log}:\n{log.read_text(errors='replace')[-3000:]}")
    return p.stdout.decode()


def fit_json(h: Harness, model: Path, args: list[str], name: str) -> dict:
    out = run_fit(h, model, ["--fit-print", "json"] + args, name)
    lines = [ln for ln in out.splitlines() if ln.strip()]
    check(len(lines) == 1, f"--fit-print json printed {len(lines)} lines, expected one JSON object:\n{out}")
    j = json.loads(lines[0])
    check(j.get("schema") == "potluck-fit/1" and j.get("unit") == "MiB", f"schema/unit: {j}")
    check(isinstance(j.get("build"), dict) and j["build"].get("commit"), f"no build commit: {j.get('build')}")
    for k in ("n_ctx", "n_ctx_train", "n_batch", "n_ubatch", "n_seq_max", "type_k", "type_v", "flash_attn", "devices", "host"):
        check(k in j, f"no '{k}' in {j}")
    check(j["n_ctx"] == 256 and j["n_seq_max"] == 1, f"n_ctx {j['n_ctx']}, n_seq_max {j['n_seq_max']}")
    host = j["host"]
    for k in ("model", "model_resident", "model_mapped_lazy", "context", "compute", "output", "self"):
        check(isinstance(host.get(k), int) and host[k] >= 0, f"host.{k}: {host}")
    # each field is rounded up on its own, so the parts may exceed the whole by one MiB
    check(0 <= host["model_resident"] + host["model_mapped_lazy"] - host["model"] <= 1, f"host model split: {host}")
    check(host["output"] >= 1, f"the output buffer is missing: {host}")
    return j


def tensor_bytes(model: Path, name: str) -> int:
    sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "gguf-py"))
    import gguf  # noqa: E402
    for t in gguf.GGUFReader(str(model)).tensors:
        if t.name == name:
            return int(t.n_bytes)
    raise TestFailure(f"no tensor {name} in {model}")


@case("fit-print-json")
def c_fit_print_json(h: Harness) -> None:
    """--fit-print json: one JSON object with the per-device model/context/compute/output figures, the context sizes
    and the build. The host model figure is split into model_resident and model_mapped_lazy: tensors that the loader
    reads lazily from the mapped file (per_layer_token_embd, here of a small generated gemma4 model with
    --lazy-mode on) are counted in model_mapped_lazy only, and with --lazy-mode off they are resident. With a draft
    model every row gets a "draft" object, folded into its self."""
    check(h.archs_bin is not None, "--archs was not given")
    gen = h.dir / "gemma4"
    gen.mkdir()
    subprocess.run([h.archs_bin, "-a", "^gemma4$", "-o", str(gen)], check=True, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, timeout=300)
    g4 = gen / "gemma4-dense.gguf"
    check(g4.is_file(), f"test-llama-archs did not write {g4}: {list(gen.iterdir())}")
    ple = tensor_bytes(g4, "per_layer_token_embd.weight")
    ple_mib = (ple + MiB - 1) // MiB

    lazy_on = fit_json(h, g4, ["-lzm", "on"], "fit-gemma4-lazy-on")
    lazy_off = fit_json(h, g4, ["-lzm", "off"], "fit-gemma4-lazy-off")
    print("lazy on :", lazy_on["host"])
    print("lazy off:", lazy_off["host"])
    check(lazy_on["host"]["model_mapped_lazy"] == ple_mib, f"lazy on: model_mapped_lazy {lazy_on['host']['model_mapped_lazy']}, expected {ple_mib} ({ple} bytes)")
    check(lazy_off["host"]["model_mapped_lazy"] == 0, f"lazy off: model_mapped_lazy {lazy_off['host']['model_mapped_lazy']}")
    check(lazy_on["host"]["model"] == lazy_off["host"]["model"], f"the host model total changed with the lazy mode: {lazy_on['host']} / {lazy_off['host']}")
    check(lazy_off["host"]["self"] - lazy_on["host"]["self"] >= ple_mib - 1, f"lazy bytes are still counted as resident: {lazy_on['host']} / {lazy_off['host']}")

    # one RPC worker: a device row, and the same figures as the text form (which rounds down)
    w = h.worker()
    rpc = ["--rpc", f"127.0.0.1:{w.port}", "-ngl", "99"]
    j = fit_json(h, h.model, rpc, "fit-rpc-json")
    print("devices:", j["devices"])
    check(len(j["devices"]) == 1, f"devices: {j['devices']}")
    d = j["devices"][0]
    check(d["index"] == 0 and d["backend"] == "RPC" and d["kind"] == "gpu", f"device: {d}")
    check(d["model"] > 50 and d["context"] > 0 and d["compute"] > 0, f"device figures: {d}")
    check(j["host"]["model_mapped_lazy"] == 0, f"llama model has no lazy tensor: {j['host']}")
    text = run_fit(h, h.model, ["--fit-print", "on"] + rpc, "fit-rpc-text").split()
    check(len(text) == 8 and text[0] == d["name"] and text[4] == "Host", f"text form changed: {text}")
    for k, v in zip(("model", "context", "compute"), text[1:4]):
        check(int(v) <= d[k] <= int(v) + 1, f"device {k}: text {v}, json {d[k]}")
    for k, v in zip(("model", "context", "compute"), text[5:8]):
        check(int(v) <= j["host"][k] <= int(v) + 1, f"host {k}: text {v}, json {j['host'][k]}")
    rows = j["devices"] + [j["host"]]
    check(all("draft" not in r for r in rows), f"a draft object without speculative args: {rows}")

    # a draft model (the same file): measured as --fit measures it, as a "draft" object folded into self
    jd = fit_json(h, h.model, rpc + ["-md", str(h.model), "-ngld", "99"], "fit-rpc-draft-json")
    rows_d = jd["devices"] + [jd["host"]]
    print("with draft:", rows_d)
    with_draft = [r for r in rows_d if "draft" in r]
    check(len(with_draft) == len(rows_d), f"every row needs a draft object: {rows_d}")
    check(sum(r["draft"]["model"] for r in rows_d) >= d["model"], f"the draft model's weights are missing: {rows_d}")
    for r, r0 in zip(rows_d, rows):
        dr = r["draft"]
        for k in ("model", "context", "compute", "output", "self"):
            check(isinstance(dr.get(k), int) and dr[k] >= 0, f"draft.{k}: {dr}")
        check(r0["self"] + dr["self"] - 1 <= r["self"] <= r0["self"] + dr["self"] + 1, f"draft not folded into self: {r} vs {r0}")


@case("known-gap-unreachable-worker-loads-locally")
def c_known_gap(h: Harness) -> None:
    """KNOWN GAP, recorded and not endorsed: with LLAMA_RPC_FILE_LOAD=required, an unreachable worker endpoint does
    not fail the load. llama-server logs 'Failed to connect', drops the endpoint (upstream 6122b566b) and places
    the model on what is left: on the host alone when no worker answers, on the other workers otherwise. If this
    case fails, the behaviour changed: decide whether that is wanted, then update this case and the Tests section
    of CHANGELOG_FOR_POTLUCK.md."""
    ref = reference(h)
    dead = h.port()
    host = load_and_compare(h, [dead], ref, {"LLAMA_RPC_FILE_LOAD": "required"}, name="host-alone")
    log = host.proc.text()
    host.stop()
    check(f"Failed to connect to 127.0.0.1:{dead}" in log, "no 'Failed to connect' line")
    check(not RE_REQUIRED.search(log), "rpc_file_load_required was logged")
    check(re.search(r"CPU(_Mapped)? model buffer size", log) is not None and "RPC0" not in log, "the model was not loaded on the host alone")

    w = h.worker(model_dir_with_copy(h, "models"))
    host = load_and_compare(h, [w.port, dead], ref, {"LLAMA_RPC_FILE_LOAD": "required"}, name="host-one-worker")
    log = host.proc.text()
    check(f"Failed to connect to 127.0.0.1:{dead}" in log, "no 'Failed to connect' line")
    check(not RE_REQUIRED.search(log), "rpc_file_load_required was logged")
    done = w.done_lines()
    check(len(done) == 1 and done[0][2] == done[0][3] > 0, f"the reachable worker did not load the whole offloaded model: {done}")


@case("spec-ngram-replay")
def c_spec_ngram_replay(h: Harness) -> None:
    """Change 24 ([TAG_RECURRENT_REPLAY]): ngram-mod on a hybrid delta-net model (a small generated qwen35moe) through an
    RPC worker. The rollback window is sized from ngram-mod's n_max, so a draft is rolled back in place: no speculative
    checkpoint is taken (timings draft_ckpt_n 0) and the recurrent state does not cross the wire per verify step.
    At temperature 0 the text is identical to the same server without speculative decoding (CPU backend)."""
    check(h.archs_bin is not None, "--archs was not given")
    gen = h.dir / "gen"
    gen.mkdir()
    subprocess.run([h.archs_bin, "-a", "^qwen35moe$", "-o", str(gen)], check=True, stdout=subprocess.DEVNULL,
                   stderr=subprocess.DEVNULL, timeout=300)
    models = sorted(gen.glob("*.gguf"))
    check(len(models) >= 1, f"test-llama-archs wrote no model: {list(gen.iterdir())}")
    model = models[0]

    # a repeating prompt; a random model at temperature 0 also tends to repeat itself, which ngram-mod drafts
    prompt = [1] + list(range(10, 26)) * 4
    n_predict = 120  # the generated model has a 256-token context

    def run(name: str, extra: list[str]) -> dict:
        w = h.worker(name=f"worker-{name}")
        x = h.proxy(w)
        host = h.host([x.port], extra=extra, name=f"host-{name}", model=model)
        host.wait_ready()
        b0 = (x.bytes_c2s, x.bytes_s2c, x.count(CMD_GRAPH_COMPUTE) + x.count(CMD_GRAPH_RECOMPUTE))
        body = {"prompt": prompt, "n_predict": n_predict, "temperature": 0, "seed": 42, "cache_prompt": False,
                "ignore_eos": True, "return_tokens": True}
        req = urllib.request.Request(f"http://127.0.0.1:{host.port}/completion", data=json.dumps(body).encode(),
                                     headers={"Content-Type": "application/json"})
        with urllib.request.urlopen(req, timeout=600) as r:
            res = json.load(r)
        b1 = (x.bytes_c2s, x.bytes_s2c, x.count(CMD_GRAPH_COMPUTE) + x.count(CMD_GRAPH_RECOMPUTE))
        host.stop()
        t = res.get("timings") or {}
        out = {"tokens": res.get("tokens") or [], "timings": t, "c2s": b1[0] - b0[0], "s2c": b1[1] - b0[1],
               "graphs": b1[2] - b0[2], "log": host.proc.text()}
        steps = max(1, out["graphs"])
        print(f"{name}: tokens {len(out['tokens'])}, draft_n {t.get('draft_n', 0)}, accepted {t.get('draft_n_accepted', 0)}, "
              f"ckpt {t.get('draft_ckpt_n', '-')}/{t.get('draft_ckpt_restore', '-')} ({t.get('draft_ckpt_bytes', '-')} B), "
              f"graphs {out['graphs']}, wire per graph: {out['c2s'] / steps:.0f} B to the worker, {out['s2c'] / steps:.0f} B back")
        return out

    base = run("base", [])
    spec = run("ngram", ["--spec-type", "ngram-mod", "--spec-ngram-mod-n-max", "8", "--spec-ngram-mod-n-min", "2",
                         "--spec-ngram-mod-n-match", "4"])

    check(len(base["tokens"]) == n_predict, f"base: {len(base['tokens'])} tokens")
    check(spec["tokens"] == base["tokens"], f"the speculative output differs from the plain decode:\n{spec['tokens']}\n{base['tokens']}")
    t = spec["timings"]
    check(t.get("draft_n", 0) > 0 and t.get("draft_n_accepted", 0) > 0, f"ngram-mod drafted or accepted nothing: {t}")
    check(t.get("draft_ckpt_n") == 0 and t.get("draft_ckpt_restore") == 0 and t.get("draft_ckpt_bytes") == 0,
          f"speculative checkpoints were taken: {t}")
    check("rolled back in place, up to 8 tokens" in spec["log"], "the server did not report a rollback window of 8")
    check("speculative checkpoint" not in spec["log"], "the server log shows a speculative checkpoint")
    # fewer verify graphs than tokens, and no state round trip: the bytes back from the worker per graph stay at the
    # plain decode's level (a checkpoint would add the whole recurrent state of the worker's layers per step)
    check(spec["graphs"] < base["graphs"], f"speculation did not save forward passes: {spec['graphs']} vs {base['graphs']}")
    check(spec["s2c"] <= base["s2c"] * 1.5 + 65536, f"bytes back from the worker: {spec['s2c']} with ngram-mod, {base['s2c']} without")


@case("draft-rollback-archs")
def c_draft_rollback_archs(h: Harness) -> None:
    """Change 24: test-llama-archs for the delta-net archs Potluck serves (qwen35moe, qwen4exp) on CPU and through a
    loopback RPC worker: draft rollback at windows 2, 8 and 16 with partial acceptance, and on CPU the bit-exact check
    (logits after an accepted draft equal with and without the rollback window)."""
    check(h.archs_bin is not None, "--archs was not given")
    w = h.worker(name="worker-archs")
    log = h.logpath("archs")
    full_env = {k: v for k, v in os.environ.items() if k not in Proc.SCRUB}
    with open(log, "wb") as out:
        p = subprocess.run([h.archs_bin, "-a", "^(qwen35moe|qwen4exp)$", "-s", "42", "--rpc", f"127.0.0.1:{w.port}"],
                           stdout=out, stderr=subprocess.STDOUT, env=full_env, timeout=800)
    text = log.read_text(errors="replace")
    print("\n".join(ln for ln in text.splitlines() if "qwen" in ln or "Summary" in ln or "rollback" in ln)[-4000:])
    check(p.returncode == 0 and "test(s) passed" in text, f"test-llama-archs exited {p.returncode}, see {log}")
    plain = re.sub(r"\x1b\[[0-9;]*m", "", text)
    for arch in ("qwen35moe", "qwen4exp"):
        rows = [ln for ln in plain.splitlines() if ln.strip(" |").startswith(arch)]
        check(any("RPC" in ln and " OK" in ln for ln in rows), f"{arch}: no passing row on the RPC worker: {rows}")
        check(any("CPU" in ln and " OK" in ln for ln in rows), f"{arch}: no passing row on CPU: {rows}")


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--server", required=True)
    ap.add_argument("--rpc-server", required=True)
    ap.add_argument("--seek-stall", required=True)
    ap.add_argument("--fit-params", default=None)
    ap.add_argument("--archs", default=None)
    ap.add_argument("--user-data", default=None)
    ap.add_argument("--work", required=True)
    ap.add_argument("case", choices=sorted(CASES))
    args = ap.parse_args()
    h = Harness(args, args.case)
    t0 = time.time()
    try:
        CASES[args.case](h)
    except Exception as e:
        h.cleanup()
        h.dump_logs()
        print(f"FAIL {args.case}: {e}")
        return 1
    h.cleanup()
    print(f"ok {args.case} ({time.time() - t0:.1f} s)")
    return 0


if __name__ == "__main__":
    sys.exit(main())

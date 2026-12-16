#!/usr/bin/env python3
"""P2 — Phía board: nhận quan sát qua TCP, chạy policy ONNX, trả hành động.

Chỉ cần numpy + onnxruntime (có wheel aarch64), không phụ thuộc JAX/FlashCHORD → chạy được trên R-Car X5H
(Linux aarch64), Raspberry Pi, hoặc container `--platform linux/arm64` (qemu) để thử trước khi có board.

Giao thức (little-endian, một kết nối TCP, TCP_NODELAY):
  yêu cầu : b"V2DQ" | uint32 n | uint32 obs_dim | n*obs_dim float32
  trả lời : b"V2DA" | uint32 n | uint32 act_dim | float32 infer_ms | n*act_dim float32
  n = số robot (world) trong lô: 1 khi điều khiển một robot thật, 512 khi đánh giá trong sim.
  infer_ms = thời gian chạy ONNX đo trên board (tách độ trễ mạng khỏi độ trễ tính toán).

  python policy_server.py --onnx policy.onnx [--host 0.0.0.0] [--port 5555] [--threads 1]
"""
from __future__ import annotations

import argparse
import platform
import socket
import struct
import time

import numpy as np
import onnxruntime as ort

REQ, REP = b"V2DQ", b"V2DA"


def recv_exact(conn: socket.socket, n: int) -> bytes:
    buf = bytearray(n); view = memoryview(buf); got = 0
    while got < n:
        k = conn.recv_into(view[got:], n - got)
        if k == 0:
            raise ConnectionError("client đóng kết nối")
        got += k
    return bytes(buf)


def serve(args) -> None:
    so = ort.SessionOptions(); so.intra_op_num_threads = args.threads; so.inter_op_num_threads = 1
    sess = ort.InferenceSession(args.onnx, so, providers=["CPUExecutionProvider"])
    inp, out = sess.get_inputs()[0], sess.get_outputs()[0]
    obs_dim = int(inp.shape[1])
    sess.run(None, {inp.name: np.zeros((1, obs_dim), np.float32)})  # khởi động
    srv = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
    srv.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
    srv.bind((args.host, args.port)); srv.listen(1)
    print(f"[board] {platform.machine()} | onnxruntime {ort.__version__} | {args.onnx} | obs {obs_dim} → "
          f"action {out.shape[1]} | {args.threads} thread | nghe {args.host}:{args.port}", flush=True)
    while True:
        conn, addr = srv.accept(); conn.setsockopt(socket.IPPROTO_TCP, socket.TCP_NODELAY, 1)
        print(f"[board] kết nối từ {addr}", flush=True)
        n_req, t_inf = 0, 0.0
        try:
            while True:
                magic, n, d = struct.unpack("<4sII", recv_exact(conn, 12))
                if magic != REQ or d != obs_dim:
                    raise ValueError(f"gói sai: magic={magic!r} obs_dim={d} (cần {obs_dim})")
                obs = np.frombuffer(recv_exact(conn, 4 * n * d), np.float32).reshape(n, d)
                t = time.perf_counter(); act = sess.run(None, {inp.name: obs})[0].astype(np.float32, copy=False)
                ms = 1000 * (time.perf_counter() - t)
                conn.sendall(struct.pack("<4sIIf", REP, n, act.shape[1], ms) + act.tobytes())
                n_req += 1; t_inf += ms
        except (ConnectionError, OSError) as e:
            print(f"[board] ngắt: {e}; {n_req} yêu cầu, ONNX trung bình {t_inf / max(n_req, 1):.3f} ms", flush=True)
        finally:
            conn.close()
        if args.once:
            break


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--onnx", required=True); p.add_argument("--host", default="0.0.0.0")
    p.add_argument("--port", type=int, default=5555); p.add_argument("--threads", type=int, default=1)
    p.add_argument("--once", action="store_true", help="thoát sau khi client đầu tiên ngắt")
    serve(p.parse_args())

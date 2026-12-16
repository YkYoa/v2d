#!/usr/bin/env python3
"""P2 — Phía PC: client cho policy_server.py, và bài đo độ trễ vòng một robot (n = 1).

  python bridge_client.py --addr 127.0.0.1:5555 --steps 5000 [--obs policy_dump.npz] [--onnx ref.onnx]
Đo round-trip (gửi quan sát → nhận hành động) cho lô 1 robot; nếu có --onnx thì so hành động nhận được với
ONNX chạy cục bộ để chắc board trả đúng số (vd sau khi quantize hoặc chạy trên kiến trúc khác).
"""
from __future__ import annotations

import argparse
import socket
import struct
import time

import numpy as np

REQ, REP = b"V2DQ", b"V2DA"


class BoardClient:
    def __init__(self, addr: str):
        host, port = addr.rsplit(":", 1)
        self.sock = socket.create_connection((host, int(port)))
        self.sock.setsockopt(socket.IPPROTO_TCP, socket.TCP_NODELAY, 1)
        self.rtt_ms: list[float] = []; self.infer_ms: list[float] = []

    def _recv(self, n: int) -> bytes:
        buf = bytearray(n); view = memoryview(buf); got = 0
        while got < n:
            k = self.sock.recv_into(view[got:], n - got)
            if k == 0:
                raise ConnectionError("board đóng kết nối")
            got += k
        return bytes(buf)

    def act(self, obs: np.ndarray) -> np.ndarray:
        obs = np.ascontiguousarray(obs, np.float32); n, d = obs.shape
        t = time.perf_counter()
        self.sock.sendall(struct.pack("<4sII", REQ, n, d) + obs.tobytes())
        magic, m, a, ms = struct.unpack("<4sIIf", self._recv(16))
        if magic != REP or m != n:
            raise ValueError(f"trả lời sai: {magic!r} n={m}")
        act = np.frombuffer(self._recv(4 * m * a), np.float32).reshape(m, a)
        self.rtt_ms.append(1000 * (time.perf_counter() - t)); self.infer_ms.append(ms)
        return act

    def summary(self) -> str:
        r, i = np.array(self.rtt_ms), np.array(self.infer_ms)
        if not len(r):
            return "chưa có yêu cầu"
        return (f"{len(r)} yêu cầu | round-trip p50 {np.percentile(r, 50):.3f} / p95 {np.percentile(r, 95):.3f} / "
                f"p99 {np.percentile(r, 99):.3f} ms | ONNX trên board p50 {np.percentile(i, 50):.3f} ms | "
                f"mạng + đóng gói p50 {np.percentile(r - i, 50):.3f} ms")


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--addr", default="127.0.0.1:5555"); p.add_argument("--steps", type=int, default=5000)
    p.add_argument("--obs", help="npz có mảng 'obs' [N, obs_dim] (từ export_flashsac_onnx.py dump)")
    p.add_argument("--onnx", help="ONNX tham chiếu chạy cục bộ để so hành động")
    p.add_argument("--obs-dim", type=int, default=504)
    a = p.parse_args()
    obs = np.load(a.obs)["obs"].astype(np.float32) if a.obs else \
        np.random.default_rng(0).standard_normal((256, a.obs_dim)).astype(np.float32)
    c = BoardClient(a.addr)
    for _ in range(50):  # khởi động
        c.act(obs[:1])
    c.rtt_ms.clear(); c.infer_ms.clear()
    acts = [c.act(obs[k % len(obs)][None])[0] for k in range(a.steps)]
    print("[bridge] n=1:", c.summary())
    if a.onnx:
        import onnxruntime as ort
        s = ort.InferenceSession(a.onnx, providers=["CPUExecutionProvider"])
        ref = s.run(None, {s.get_inputs()[0].name: obs})[0]
        got = np.stack(acts[:len(obs)])
        print(f"[bridge] max|board - ONNX cục bộ| = {np.abs(got - ref[:len(got)]).max():.2e} trên {len(got)} quan sát")


if __name__ == "__main__":
    main()

#!/usr/bin/env python3
"""P2 — Vòng kín sim ↔ board: evaluate_policy.py của FlashCHORD, nhưng mỗi bước gửi quan sát qua TCP tới
board_runtime/policy_server.py (trên board, hoặc container arm64) và dùng hành động board trả về.

Chạy trong venv FlashCHORD, từ thư mục flash_chord:
  V2D_BOARD_ADDR=127.0.0.1:5555 python /path/eval_bridge_in_sim.py scripts/evaluate_policy.py \
      evaluation.checkpoint=/path/policy_xxx.safetensors evaluation.world_count=512 evaluation.metrics_output=/path/bridge.metrics.json
(checkpoint chỉ để khôi phục cấu hình môi trường; trọng số của nó KHÔNG sinh hành động.)
"""
import os, runpy, sys

import numpy as np
import jax
import jax.numpy as jnp

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "board_runtime"))
from bridge_client import BoardClient  # noqa: E402

import flash_chord.evaluation.harness as harness  # noqa: E402

client = BoardClient(os.environ.get("V2D_BOARD_ADDR", "127.0.0.1:5555"))


def load_board_policy(checkpoint, training, observation, action_dim, *, deterministic, device=None):
    print(f"[bridge-in-sim] hành động lấy từ board {os.environ.get('V2D_BOARD_ADDR', '127.0.0.1:5555')}, "
          f"obs {observation.shape} → action {action_dim}")

    def policy_action(_state, obs, key):
        a = client.act(np.asarray(obs, dtype=np.float32))
        assert a.shape[1] == action_dim
        return jax.device_put(jnp.asarray(a), device), key

    return None, policy_action, jax.random.PRNGKey(0), {}


harness.load_flash_sac_policy = load_board_policy
script = sys.argv[1]; sys.argv = [script, *sys.argv[2:]]
try:
    runpy.run_path(script, run_name="__main__")
finally:
    print("[bridge-in-sim]", client.summary())

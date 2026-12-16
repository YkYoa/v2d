#!/usr/bin/env python3
"""Track 3 — mesh nộp CD-O cho mọi (episode, vật) của roster, CÙNG hệ vật với quỹ đạo (ego_recon dùng chính mesh này cho FoundationPose).
  (a) scan: mesh public của NVIDIA (hệ vật = hệ pose mocap / FP) — vật không có scan (wooden_spoon) thì dùng mesh tự dựng
  (b) recon: mesh tự dựng (SAM 3D Objects, outputs/track3/meshes/<vật>/<vật>.glb hoặc meshes_ep/<ep>/<vật>.glb nếu có)
→ outputs/track3/submit_meshes/{scan,recon}/episode_XXXXXX/<vật>.glb
  python submit_meshes.py [--variant scan recon]
"""
from __future__ import annotations

import argparse
import json
import shutil
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from fp_prep import DATA, OWN_MESH  # noqa: E402

ROOT = Path("/home/hoangpham/v2d/outputs/track3")
ROSTER = Path("/home/hoangpham/v2d/data/track3_kaggle/roster.json")


def scan_file(nm):
    d = DATA / "mesh" / nm
    for f in (d / f"{nm}.glb", d / f"{nm}_visual.glb"):
        if f.exists():
            return f
    return None


def own_file(nm, ep):
    for f in (ROOT / "meshes_ep" / f"{ep:06d}" / f"{nm}.glb", OWN_MESH / nm / f"{nm}.glb"):
        if f.exists():
            return f
    return None


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--variant", nargs="+", default=["scan", "recon"])
    a = ap.parse_args()
    roster = json.load(open(ROSTER)); rep = {}
    for var in a.variant:
        miss = []
        for ep, objs in roster.items():
            od = ROOT / "submit_meshes" / var / f"episode_{int(ep):06d}"; od.mkdir(parents=True, exist_ok=True)
            for nm in objs:
                src = (scan_file(nm) or own_file(nm, int(ep))) if var == "scan" else own_file(nm, int(ep))
                if src is None:
                    miss.append(f"{ep}/{nm}"); continue
                shutil.copy(src, od / f"{nm}.glb")
        rep[var] = {"missing": miss}
        print(var, "thiếu:", miss or "không")
    json.dump(rep, open(ROOT / "submit_meshes" / "report.json", "w"), indent=1)


if __name__ == "__main__":
    main()

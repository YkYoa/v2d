#!/usr/bin/env python3
"""Bảng tổng hợp harness FORM-HOI Track 1: mỗi episode giả lập → CD-H/CD-O (căn frame 0) của baseline (MediaPipe-fit)
và bản cuối (SAM 3D Body sm9 + vật đưa về thang độ sâu thân). Đọc outputs/formhoi/ep*_moge/formhoi_eval*.json.
  python track1_submit/formhoi_summary.py [--root data/formhoi_t1] [--out outputs/formhoi/summary.md]
"""
import argparse, json
from pathlib import Path

ap = argparse.ArgumentParser(); ap.add_argument("--root", default="data/formhoi_t1")
ap.add_argument("--runs", default="outputs/formhoi"); ap.add_argument("--out", default="outputs/formhoi/summary.md"); a = ap.parse_args()
meta = {m["episode_index"]: m for m in map(json.loads, open(Path(a.root) / "meta" / "episodes_metadata.jsonl"))}
rows = ["| ep | seq | cam | base CD-H | base CD-O | final CD-H | final CD-O | tâm vật (cm) | size× |", "|---|---|---|---|---|---|---|---|---|"]
fin_h, fin_o = [], []
for e, m in sorted(meta.items()):
    r = Path(a.runs) / f"ep{e}_moge"
    ld = lambda n: json.load(open(r / n)) if (r / n).exists() else None
    b, f = ld("formhoi_eval_base.json"), ld("formhoi_eval_final.json")
    g = lambda d, k: f"{d[k]:.1f}" if d else "—"
    if f: fin_h.append(f["CD_H_cm"]); fin_o.append(f["CD_O_cm"])
    rows.append(f"| {e} | {m['sequence_id'][20:]} | {m['camera'].split('_')[0]} | {g(b,'CD_H_cm')} | {g(b,'CD_O_cm')} | {g(f,'CD_H_cm')} | {g(f,'CD_O_cm')} | "
                f"{f['obj_center_err_cm']['median'] if f else '—'} | {f['obj_size_pred_vs_gt'] if f else '—'} |")
if fin_h:
    rows.append(f"| **mean** | {len(fin_h)} ep | | | | **{sum(fin_h)/len(fin_h):.1f}** | **{sum(fin_o)/len(fin_o):.1f}** | | |")
txt = "\n".join(rows); print(txt); Path(a.out).write_text(txt + "\n")

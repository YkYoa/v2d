#!/usr/bin/env python3
"""Track 3 (agent B) — chuẩn bị `data/` của kit cho tools/pack_submission.py.

  --real : data/track_3_sample_submission.parquet (= sample Kaggle auc) + data/track_3_evaluation_objects.json (từ roster)
  --test EP [EP…] : bộ THỬ trên episode public (có mocap) → <out>/sample_test.parquet, objects_test.json, tracks_test.json
                    (config.scored_episodes = các EP) để chạy pack thử: pack_submission.py --config tracks_test.json --sample sample_test.parquet
  python track3/submit_prepare_kit.py --real
  python track3/submit_prepare_kit.py --test 11 21 --out outputs/track3/submission_test
"""
from __future__ import annotations

import argparse
import json
import shutil
from pathlib import Path

import pyarrow as pa
import pyarrow.parquet as pq

W = Path("/home/hoangpham/v2d"); KIT = W / "kit/v2d_submission_kit"; DATA = W / "data/v2d_challenge/track_3/public"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--real", action="store_true"); ap.add_argument("--test", nargs="*", type=int); ap.add_argument("--out", default=str(W / "outputs/track3/submission_test"))
    a = ap.parse_args()
    if a.real:
        (KIT / "data").mkdir(exist_ok=True)
        shutil.copy(W / "data/track3_kaggle/auc_sample.parquet", KIT / "data/track_3_sample_submission.parquet")
        roster = json.load(open(W / "data/track3_kaggle/roster.json"))
        (KIT / "data/track_3_evaluation_objects.json").write_text(json.dumps({"episodes": roster}, indent=1))
        print("kit data/: sample + roster", sorted(int(k) for k in roster))
    if a.test:
        out = Path(a.out); out.mkdir(parents=True, exist_ok=True); ids, eps = [], {}
        kt = out / "kit_test"; shutil.rmtree(kt, ignore_errors=True); shutil.copytree(KIT, kt, ignore=shutil.ignore_patterns("data")); (kt / "data").mkdir()   # packer đọc roster cứng ở ROOT/data
        for e in a.test:
            rows = pq.read_table(DATA / f"data/chunk-000/episode_{e:06d}.parquet").column("observation.objects").to_pylist()
            names = [o["name"] for o in rows[0]]; eps[str(e)] = names
            ids += [f"track_3/e{e:06d}/w000/f{f:06d}/o{k}" for f in range(len(rows)) for k in range(len(names))]
        pq.write_table(pa.table({"row_id": ids}), kt / "data/track_3_sample_submission.parquet")
        (kt / "data/track_3_evaluation_objects.json").write_text(json.dumps({"episodes": eps}, indent=1))
        cfg = json.load(open(KIT / "config/tracks.json")); cfg["tracks"]["track_3"]["scored_episodes"] = sorted(a.test) if "tracks" in cfg else None
        if cfg.get("tracks") is None:
            raise SystemExit("config/tracks.json: không thấy khoá 'tracks'")
        (kt / "config/tracks.json").write_text(json.dumps(cfg, indent=1))
        print(f"kit thử {kt}: {len(ids)} dòng, {eps} → chạy python {kt}/tools/pack_submission.py --track track_3 …")


if __name__ == "__main__":
    main()

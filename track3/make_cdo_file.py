"""Track 3 — tách file nộp cho bảng CD-O từ file nộp chung (bằng chính hàm trong kit của BTC) và kiểm hợp lệ cả hai. KHÔNG nộp.
   cd ~/v2d/kit/v2d_submission_kit && python ~/v2d/track3/make_cdo_file.py FILE.parquet      → FILE.cd-o.parquet"""
import json, sys
from pathlib import Path
import pandas as pd
K = Path.cwd(); sys.path[:0] = [str(K), str(K / "submit")]
from v2dlb.track3_pose import cd_o_submission
from v2d_submit import CONFIG, validate_submission

src = Path(sys.argv[1]).resolve(); out = src.with_name(src.stem + ".cd-o.parquet"); cfg = json.loads(Path(CONFIG).read_text())
frame = validate_submission(src, "track_3", cfg)
cd_o_submission(frame, pd.read_parquet(K / "data/track_3_mesh_sample_submission.parquet"),
                json.loads((K / "data/track_3_evaluation_objects.json").read_text())["episodes"]).to_parquet(out, index=False)
d = validate_submission(out, "track_3_mesh", cfg); print(f"hợp lệ: {out} ({len(d):,} dòng)")

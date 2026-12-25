#!/usr/bin/env bash
# Chạy trên lab_1 (4090): giải nén gói đồng bộ từ lab_3 (script + recon Track 3), đổi đường dẫn sang /data2, sao lưu bản cũ trước.
#   gói tạo trên lab_3: tar -chzf tmp/sync1/b.tgz -T tmp/sync1/list.txt  → đưa lên lab_1 ở /data2/huyhoang/v2d/tmp/sync1/b.tgz
set -euo pipefail
OLD=/home/hoangpham/v2d; W=/data2/huyhoang/v2d; cd $W; B=$W/tmp/sync1/b.tgz; BK=$W/tmp/bk_$(date +%m%d_%H%M)
mkdir -p "$BK"; tar -tzf "$B" | while read -r f; do [ -e "$f" ] && echo "$f"; done > "$BK/list.txt" || true
tar -chf "$BK/cu.tar" -T "$BK/list.txt"; echo "sao luu $(wc -l < "$BK/list.txt") file cu -> $BK/cu.tar"
tar -xzf "$B"
tar -tzf "$B" | grep -E '\.(sh|py)$' | xargs sed -i "s#$OLD#$W#g"
# lab_1 có người khác dùng: luôn chừa >= 4 GB sau khi job chạy, mỗi lúc 1 bản train
sed -i -E 's#^JOB_NEED=7000; RESERVE=0; MARGIN=[^;]*;#JOB_NEED=7000; RESERVE=0; MARGIN=${GATE_MARGIN:-4000};#' t3_gate_policy.sh
grep -n '^JOB_NEED' t3_gate_policy.sh; echo 1 > outputs/.t3_max_train
cat > tmp/sync1/fixnpz.py <<'P'
import glob, os, sys
import numpy as np
old, w = sys.argv[1:3]
n = 0
for f in sorted(glob.glob(w + '/outputs/track3/eval_ep*/recon*.npz')):
    if os.path.basename(f) not in ('recon.npz', 'recon_buoc3.npz', 'recon_final.npz', 'recon_grip3.npz'):
        continue
    d = dict(np.load(f, allow_pickle=True)); ch = False
    for k, a in d.items():
        if a.dtype.kind in 'UO' and old in str(a):
            d[k] = np.array([str(x).replace(old, w) for x in a.ravel()]).reshape(a.shape); ch = True
    if ch:
        np.savez(f, **d); n += 1
    miss = [str(p) for p in d.get('mesh_paths_all', []) if not os.path.exists(str(p))]
    if miss:
        print('THIEU MESH', f, miss)
print('doi duong dan', n, 'file npz')
P
m3/.venv/bin/python tmp/sync1/fixnpz.py $OLD $W
grep -rl "$OLD" t3_eval_train.sh t3_gate.sh t3_gate_policy.sh gpu_lock.sh phone_demo.sh server/t3_final_queue.sh track3/*.py phone_demo/*.py || echo "khong con duong dan lab_3"

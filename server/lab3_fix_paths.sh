#!/usr/bin/env bash
# lab_3: đổi mọi đường dẫn /data2/huyhoang → /home/hoangpham sau khi chép từ server cũ (không có /data2 trên lab_3).
#  1) file văn bản (script, venv: pyvenv.cfg/shebang/.pth/RECORD, json/yaml) — sed tại chỗ
#  2) symlink trỏ đường dẫn cũ — tạo lại
#  3) .npz có chuỗi đường dẫn (mesh_paths_all, mesh_path… lưu UTF-32 nên grep không thấy) — nạp/thay/lưu lại bằng python
# Chạy lại được (lần 2 không còn gì để đổi).   bash ~/v2d/lab3_fix_paths.sh
set -u; OLD=/data2/huyhoang; NEW=/home/hoangpham; cd $NEW
n=0; while IFS= read -r f; do sed -i "s#$OLD#$NEW#g" "$f"; n=$((n+1)); done < <(grep -rIl --exclude-dir=.git "$OLD" v2d uv_python hf_cache 2>/dev/null)
echo "1) đã sửa $n file văn bản"
n=0; while IFS= read -r l; do t=$(readlink "$l"); ln -sfn "${t/#$OLD/$NEW}" "$l"; n=$((n+1)); done < <(find v2d uv_python hf_cache -type l -lname "$OLD*" 2>/dev/null)
echo "2) đã tạo lại $n symlink"
$NEW/v2d/m3/.venv/bin/python - <<'PY'
import numpy as np, pathlib
OLD, NEW = "/data2/huyhoang", "/home/hoangpham"; n = 0
for f in pathlib.Path("/home/hoangpham/v2d/outputs").rglob("*.npz"):
    try:
        z = np.load(f, allow_pickle=True); d = {k: z[k] for k in z.files}
    except Exception:
        continue
    ch = False
    for k, v in d.items():
        if v.dtype.kind == "U" and np.char.find(v, OLD).max(initial=-1) >= 0:
            d[k] = np.char.replace(v, OLD, NEW); ch = True
        elif v.dtype == object and any(isinstance(x, str) and OLD in x for x in v.ravel()):
            d[k] = np.array([x.replace(OLD, NEW) if isinstance(x, str) else x for x in v.ravel()], dtype=object).reshape(v.shape); ch = True
    if ch:
        np.savez(f, **d); n += 1
print(f"3) đã sửa {n} file .npz")
PY
echo "còn lại (văn bản): $(grep -rIl --exclude-dir=.git "$OLD" v2d uv_python 2>/dev/null | wc -l) file, symlink: $(find v2d uv_python -type l -lname "$OLD*" | wc -l)"

"""Track 1 — CHỐT cách chia FORM-HOI cho mô hình sửa khoảng cách (viết 25/12, TRƯỚC khi xem số nào). Chạy ở ~/v2d:
  m3/.venv/bin/python server/t1_split.py      → data/form_hoi/split.json (chạy lại ra y hệt; từ chối ghi đè nếu khác)
Luật (chỉ dựa vào meta.csv, không dựa vào điểm):
  • test  : người CHƯA từng tải về (001 002 004 005 006 007 010 013) × 14 loại vật chưa từng tải × chuỗi CARI4D chưa học → 12 clip, mỗi clip một loại vật, chia đều 4 camera.
  • val   : người 009 012 015 × 10 loại vật khác chưa từng tải × CARI4D chưa học → 10 clip.
  • train : 11 người còn lại × các loại vật còn lại (gồm 23 clip đã có, ep100–122). Người và loại vật của ba tập không giao nhau.
  • Loại vật xếp theo md5(tên), chuỗi trong mỗi loại xếp theo md5(tên chuỗi) → không ai chọn tay. test chỉ được mở MỘT lần, sau khi đã chọn xong mô hình bằng val."""
import csv, hashlib, json, sys
from pathlib import Path
D = Path("data/form_hoi"); rows = list(csv.DictReader(open(D / "meta.csv"))); h = lambda s: hashlib.md5(s.encode()).hexdigest(); yes = lambda v: str(v).lower() in ("true", "1")
TEP, VAP = {"001", "002", "004", "005", "006", "007", "010", "013"}, {"009", "012", "015"}; CAM = ["front", "back", "left", "right"]
for r in rows: r["person"] = r["person"].zfill(3); r["frames"] = int(float(r["frames"]))
used_p, used_o = {r["person"] for r in rows if yes(r["local"])}, {r["obj"] for r in rows if yes(r["local"])}; assert not used_p & (TEP | VAP)
new = sorted({r["obj"] for r in rows} - used_o, key=h); ok = lambda P, o: [r for r in rows if r["person"] in P and r["obj"] == o and not yes(r["c4d_train"]) and 150 <= r["frames"] <= 900]
TEO = [o for o in new if ok(TEP, o)][:14]; VAO = [o for o in new if o not in TEO and ok(VAP, o)][:10]; TRO = sorted({r["obj"] for r in rows} - set(TEO) - set(VAO))
def pick(P, objs, k):
    out, cnt = [], {}
    for o in objs:                                                              # mỗi loại vật 1 chuỗi, ưu tiên người đang có ít clip nhất
        r = min(ok(P, o), key=lambda r: (cnt.get(r["person"], 0), h(r["seq"]))); cnt[r["person"]] = cnt.get(r["person"], 0) + 1; out.append(dict(seq=r["seq"], person=r["person"], obj=o, frames=r["frames"], cam=CAM[len(out) % 4]))
        if len(out) == k: break
    return out
trp = sorted({r["person"] for r in rows} - TEP - VAP); tr = sorted((r for r in rows if r["person"] in trp and r["obj"] in TRO and 150 <= r["frames"] <= 900), key=lambda r: h(r["seq"]))
S = dict(test_persons=sorted(TEP), val_persons=sorted(VAP), train_persons=trp, test_objects=TEO, val_objects=VAO, train_objects=TRO, test=pick(TEP, TEO, 12), val=pick(VAP, VAO, 10), train_pool=[dict(seq=r["seq"], person=r["person"], obj=r["obj"], frames=r["frames"], c4d_train=yes(r["c4d_train"]), local=yes(r["local"])) for r in tr])
f = D / "split.json"; s = json.dumps(S, indent=1, ensure_ascii=False)
if f.exists() and f.read_text() != s: sys.exit("split.json đã chốt và KHÁC kết quả mới → không ghi đè")
f.write_text(s); print("md5", h(s)); print("test objects", TEO); print("val objects", VAO); print("train pool", len(tr), "chuoi, chua hoc boi CARI4D:", sum(not yes(r["c4d_train"]) for r in tr), "local:", sum(yes(r["local"]) for r in tr))
for k in ("test", "val"): print("==", k); [print("  ", r["person"], r["obj"], r["frames"], r["cam"], r["seq"]) for r in S[k]]

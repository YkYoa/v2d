import json, sys, os
for e in sys.argv[1:]:
    f = f"/home/hoangpham/v2d/outputs/track3/eval_ep{e}/report.json"
    if not os.path.exists(f):
        print(f"ep{e}: chưa có"); continue
    r = json.load(open(f)); q = r["objects_quality"]
    print(f"ep{e} chính={r['object']}", {k: (v["good_frames"], v["fp_frames"], v["iou_median"], v["static_frac"]) for k, v in q.items()},
          "ICP", r["check_icp_mm_median"], r["check_icp_ok_frac"], "tay", {k: v["visible_frac"] for k, v in r["hands"].items()})

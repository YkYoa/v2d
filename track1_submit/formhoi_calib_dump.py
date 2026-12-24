"""In calib (edex) của các seq FORM-HOI: tiêu cự, điểm chính, vị trí camera theo từng buổi calib → xem rig có cố định không.
   python3 track1_submit/formhoi_calib_dump.py ~/v2d/data/form_hoi/seq"""
import json, sys, glob, os, re
import math
rows = {}
for d in sorted(glob.glob(os.path.join(sys.argv[1], '*', '*'))):
    meta = open(os.path.join(d, 'hoi_metadata.yaml')).read()
    cal = re.search(r'calib_seq_name:\s*(\S+)', meta).group(1)
    if cal in rows: continue
    E = json.load(open(os.path.join(d, 'edex')))
    seg = E[0] if isinstance(E, list) else E
    out = []
    for i, c in enumerate(seg['cameras']):
        f = c['intrinsics']['focal'][0]; p = c['intrinsics']['principal']; T = c['transform']
        t = [T[0][3], T[1][3], T[2][3]]
        out.append(f"c{i}:{c.get('name','')} f={f:.1f} pp=({p[0]:.0f},{p[1]:.0f}) t=({t[0]:+.2f},{t[1]:+.2f},{t[2]:+.2f}) |t|={math.dist(t,[0,0,0]):.2f}")
    rows[cal] = out
    print(cal, '| keys:', [k for k in seg.keys() if k != 'cameras'], '| n_cam', len(seg['cameras']))
    for o in out: print('   ', o)

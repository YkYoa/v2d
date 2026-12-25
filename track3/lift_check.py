"""Track 3 — robot có thật sự nhấc vật không, và lệch khỏi đường mẫu lúc nào (đọc file kết quả evaluator, không cần GPU).
   python track3/lift_check.py [results_fixz]     (chạy ở ~/v2d trên lab_3)"""
import pandas as pd,numpy as np,glob,sys; D=(sys.argv[1:] or ["results_best"])[0]
from scipy.spatial.transform import Rotation as Rt
print("nang mau = do cao toi da vat mau duoc nhac (cm); nang that = cua robot; bam% = so frame robot cung nhac >3cm khi mau nhac >3cm; THEO% = nhu tren va vat cach mau <5cm (bam% bi danh lua khi thia roi vat tren mieng noi: ep6 96% -> 28%)")
print("%-3s %-18s %5s | %6s %6s %5s %5s | lech lan dau >5cm / >30do (%% clip), mau da nhac chua | xoay mau tong | cuoi: cm, do"%("ep","vat","T","n.mau","n.that","bam%","THEO%"))
for f in sorted(glob.glob(f"/home/hoangpham/v2d/outputs/track3/submission/{D}/episode_*.parquet")):
    d=pd.read_parquet(f); e=int(f[-14:-8])
    for o,g in d.groupby("object_body_name",observed=True):
        g=g.sort_values("step"); P=lambda k:g[[f"{k}_position_{a}" for a in "xyz"]].to_numpy(float); Q=lambda k:Rt.from_quat(g[[f"{k}_quaternion_{a}" for a in "xyzw"]].to_numpy(float))
        a,r=P("achieved"),P("reference"); qa,qr=Q("achieved"),Q("reference"); T=len(a)
        pe=np.linalg.norm(a-r,axis=1)*100; ae=np.degrees((qa.inv()*qr).magnitude())
        zr=(r[:,2]-r[0,2])*100; za=(a[:,2]-a[0,2])*100; up=zr>3
        h=lambda x,t: (int(np.argmax(x>t)) if (x>t).any() else None); i,j=h(pe,5),h(ae,30); s=lambda i: "-" if i is None else "%d%%%s"%(100*i/T,"^" if zr[i]>3 else "_")
        rm=np.degrees((qr[0].inv()*qr).magnitude()).max()
        print("%-3d %-18s %5d | %6.1f %6.1f %5s %5s | %6s %6s | %4.0f | %5.1f %4.0f"%(e,o,T,zr.max(),za.max(),"-" if not up.any() else "%d"%(100*(za[up]>3).mean()),"-" if not up.any() else "%d"%(100*((za[up]>1.5)&(pe[up]<5)).mean()),s(i),s(j),rm,pe[-1],ae[-1]))

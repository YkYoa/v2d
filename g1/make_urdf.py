"""Ghép G1 (thân 29 khớp, bỏ bàn tay gốc) + 2 bàn tay Sharpa Wave → 1 URDF 58 khớp (7 khớp tay + 22 khớp ngón, mỗi bên). CPU, 1 giây, ~/v2d:
  m3/.venv/bin/python g1/make_urdf.py --lean 20      → flash_chord/.../assets/urdfs/g1_sharpa/g1_sharpa_58dof.urdf
Chân và eo KHOÁ ở tư thế đứng (sau này SONIC lo); gốc toạ độ = sàn giữa hai bàn chân, x = trước mặt. Giữ nguyên tên khớp của Unitree.
Gắn tay: ngón dọc cẳng tay, lòng bàn tay úp xuống, ngón cái vào trong — trùng cách NVIDIA gắn Sharpa lên Vega. ADAPTER = bề dày tấm đỡ (chưa có bản vẽ thật)."""
import argparse, copy, math, os, xml.etree.ElementTree as E, numpy as np
from scipy.spatial.transform import Rotation as Rt
RG = os.path.expanduser("~/v2d/video_to_data/robotic_grounding"); FC = f"{RG}/flash_chord/src/flash_chord/assets"
SRC = f"{RG}/source/robotic_grounding/robotic_grounding/assets/urdfs/g1/main_nodex.urdf"; HAND = FC + "/urdfs/sharpawave/{}_sharpawave.urdf"; OUT = f"{FC}/urdfs/g1_sharpa/g1_sharpa_58dof.urdf"
FLANGE, ADAPTER, ADAPTER_KG = 0.0415, 0.02, 0.10                 # mặt bích wrist_yaw (theo khớp gắn Dex3 / tay cao su của Unitree) + tấm đỡ
ARM = ("shoulder_pitch", "shoulder_roll", "shoulder_yaw", "elbow", "wrist_roll", "wrist_pitch", "wrist_yaw")
STAND = {"hip_pitch": -0.312, "knee": 0.669, "ankle_pitch": -0.363}   # tư thế đứng mặc định của NVIDIA cho G1
CAM = ("0.0576235 0.01753 0.42987", "0 0.8307767239493009 0")       # RealSense D435 trên đầu G1, theo URDF chính thức của Unitree (g1_29dof_rev_1_0)
f = lambda s: np.array([float(x) for x in (s or "0 0 0").split()]); g = lambda v: " ".join(f"{x:.9g}" for x in v)

def freeze(j, q):
    o = j.find("origin")
    if o is None: o = E.Element("origin", {"xyz": "0 0 0", "rpy": "0 0 0"}); j.insert(0, o)
    o.set("rpy", g((Rt.from_euler("xyz", f(o.get("rpy"))) * Rt.from_rotvec(q * f(j.find("axis").get("xyz")))).as_euler("xyz"))); j.set("type", "fixed")
    for t in ("axis", "limit", "dynamics", "safety_controller"):
        for c in j.findall(t): j.remove(c)

def fixed(name, parent, child, xyz, rpy):
    j = E.Element("joint", {"name": name, "type": "fixed"}); E.SubElement(j, "origin", {"xyz": xyz, "rpy": rpy}); E.SubElement(j, "parent", {"link": parent}); E.SubElement(j, "child", {"link": child}); return j

def link(name, kg, com="0 0 0", i=1e-4):
    l = E.Element("link", {"name": name}); n = E.SubElement(l, "inertial"); E.SubElement(n, "origin", {"xyz": com, "rpy": "0 0 0"}); E.SubElement(n, "mass", {"value": str(kg)})
    E.SubElement(n, "inertia", {"ixx": str(i), "iyy": str(i), "izz": str(i), "ixy": "0", "ixz": "0", "iyz": "0"}); return l

def build(lean):
    r = E.parse(SRC).getroot(); r.set("name", "g1-sharpa-58dof"); keep = {f"{s}_{a}_joint" for s in ("left", "right") for a in ARM}
    drop = {"left_rubber_hand", "right_rubber_hand", "imu_in_torso", "imu_in_pelvis", "mid360_link", "LL_FOOT", "LR_FOOT", "logo_link", "pelvis_contour_link"}
    for e in list(r):
        if e.tag not in ("link", "joint"): r.remove(e)
        elif e.tag == "link" and e.get("name") in drop: r.remove(e)
        elif e.tag == "joint" and e.find("child").get("link") in drop: r.remove(e)
    for j in r.findall("joint"):
        n = j.get("name")
        if j.get("type") != "fixed" and n not in keep: freeze(j, math.radians(lean) if n == "waist_pitch_joint" else next((v for k, v in STAND.items() if k in n), 0.0))
    for l in r.findall("link"):                                       # chân cố định: bỏ khối va chạm, chỉ giữ hình
        if any(k in l.get("name") for k in ("hip", "knee", "ankle")): [l.remove(c) for c in l.findall("collision")]
    J = {j.find("child").get("link"): j for j in r.findall("joint")}; p, R, k = np.zeros(3), Rt.identity(), "left_ankle_roll_link"; ch = []
    while k != "pelvis": ch.append(J[k]); k = J[k].find("parent").get("link")
    for j in reversed(ch): o = j.find("origin"); p = p + R.apply(f(o.get("xyz"))); R = R * Rt.from_euler("xyz", f(o.get("rpy")))
    hp = -(p + R.apply([0, 0, -0.037]))[2]                            # đế chân dưới khớp cổ chân 3,7 cm (khung LL_FOOT)
    r.insert(0, link("root", 1.0, i=0.1)); r.append(fixed("base_offset", "root", "pelvis", f"0 0 {hp:.6f}", "0 0 0"))
    r.append(link("head_camera", 0.075, i=2e-5)); r.append(fixed("head_camera_mount", "torso_link", "head_camera", *CAM))
    for s, S, sg in (("left", "L", 1), ("right", "R", -1)):
        for e in E.parse(HAND.format(s)).getroot():
            if e.tag in ("link", "joint"): r.append(copy.deepcopy(e))
        r.append(link(f"{s}_hand_adapter", ADAPTER_KG)); r.append(fixed(f"{S}_adapter", f"{s}_wrist_yaw_link", f"{s}_hand_adapter", g([FLANGE + ADAPTER / 2, 0, 0]), "0 0 0"))
        r.append(fixed(f"{S}_hand_mount", f"{s}_wrist_yaw_link", f"{s}_hand_C_MC", g([FLANGE + ADAPTER, 0, 0]), g([-sg * math.pi / 2, 0, -sg * math.pi / 2])))
    act = [j.get("name") for j in r.findall("joint") if j.get("type") != "fixed"]; assert len(act) == 58, len(act)
    kg = {s: sum(float(l.find("inertial/mass").get("value")) for l in E.parse(HAND.format(s)).getroot().findall("link") if l.find("inertial/mass") is not None) for s in ("left", "right")}
    return r, hp, kg

if __name__ == "__main__":
    ap = argparse.ArgumentParser(); ap.add_argument("--lean", type=float, default=20); ap.add_argument("--out", default=OUT); a = ap.parse_args()
    r, hp, kg = build(a.lean); os.makedirs(os.path.dirname(a.out), exist_ok=True); E.indent(r); E.ElementTree(r).write(a.out, encoding="utf-8", xml_declaration=True)
    miss = [m.get("filename") for m in r.iter("mesh") if not os.path.exists(os.path.join(os.path.dirname(a.out), m.get("filename")))]
    tot = sum(float(m.get("value")) for m in r.iter("mass")) - 1
    print(f"{a.out}\n58 khớp | khớp chậu cao {hp:.3f} m | gốc thân {hp + .044:.3f} m | nghiêng {a.lean:.0f}° | robot {tot:.1f} kg, mỗi tay Sharpa {kg['left']:.2f}/{kg['right']:.2f} kg | thiếu lưới: {miss or 'không'}")

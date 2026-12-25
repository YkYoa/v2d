"""Khung robot G1 (chân + eo khoá) + 2 bàn tay Sharpa Wave cho FlashCHORD — cùng cấu trúc 58 khớp với Vega + Sharpa của NVIDIA, chỉ khác tên khớp tay, thông số động cơ và khối va chạm."""
from __future__ import annotations
from dataclasses import dataclass, field
from pathlib import Path
import re
import newton
from flash_chord.assets import ASSETS_DIR
from flash_chord.embodiments import vega_sharpa as V
from flash_chord.embodiments.base import register_embodiment
from flash_chord.embodiments.g1_dex3 import _replace_cylinders_with_capsules

ARM = ("shoulder_pitch", "shoulder_roll", "shoulder_yaw", "elbow", "wrist_roll", "wrist_pitch", "wrist_yaw")
_A5020, _A4010 = 0.003609725, 0.00425                                    # quán tính rôto động cơ G1 (NVIDIA, g1_dex3.py)

def _controls() -> dict[str, dict]:
    """Ngón: thông số Sharpa đã hiệu chỉnh của NVIDIA. Tay: kp/kd Unitree dùng trên robot thật (xr_teleoperate: tay 80/3, cổ tay 40/1.5), mô-men và tốc độ tối đa theo URDF."""
    o = {k: v for k, v in V._joint_control_overrides().items() if "_arm_j" not in k}
    m = lambda kp, kd, a, e, v: {"kp": kp, "kd": kd, "armature": a, "effort_limit": e, "velocity_limit": v, "friction": None}
    o[r"_(?:shoulder_(?:pitch|roll|yaw)|elbow)_joint$"] = m(80.0, 3.0, _A5020, 25.0, 37.0); o[r"_wrist_roll_joint$"] = m(40.0, 1.5, _A5020, 25.0, 37.0); o[r"_wrist_(?:pitch|yaw)_joint$"] = m(40.0, 1.5, _A4010, 5.0, 22.0)
    return o

@dataclass
class G1SharpaConfig(V.VegaSharpaConfig):
    urdf_path: Path = ASSETS_DIR / "urdfs" / "g1_sharpa" / "g1_sharpa_58dof.urdf"
    asset_id: str | None = None                                          # URDF tự sinh (g1/make_urdf.py) nên không khoá mã băm
    asset_sha256: str | None = None
    joint_overrides: dict[str, dict] = field(default_factory=_controls)
    semantic_frame_names: tuple[str, ...] = ("head_camera",)

class _Alias:
    """Cho phần dựng của Vega thấy tên <L|R>_arm_j1..7 thay cho tên khớp Unitree, rồi trả lại tên thật."""
    M = {f"{s}_{a}_joint": f"{s[0].upper()}_arm_j{i}" for s in ("left", "right") for i, a in enumerate(ARM, 1)}
    def __init__(self, b): self.b = b
    def __enter__(self):
        self.old = list(self.b.joint_label); self.b.joint_label[:] = [re.sub(r"[^/]+$", lambda m: self.M.get(m[0], m[0]), x) for x in self.old]
    def __exit__(self, *a): self.b.joint_label[:] = self.old

@register_embodiment("g1_sharpa")
class G1Sharpa(V.VegaSharpa):
    name = "g1_sharpa"
    def __init__(self, config: G1SharpaConfig | None = None) -> None: self.config = config or G1SharpaConfig()
    def _apply_control_config(self, builder: newton.ModelBuilder) -> None:
        _replace_cylinders_with_capsules(builder, 0); super()._apply_control_config(builder)
        for j, l in enumerate(builder.joint_label):                       # arm_feedback_scale của Vega dò theo tên _arm_j → áp lại cho tên Unitree
            if l.rsplit("/", 1)[-1] in _Alias.M: d = builder.joint_qd_start[j]; builder.joint_target_ke[d] *= self.config.arm_feedback_scale; builder.joint_target_kd[d] *= self.config.arm_feedback_scale
    def _extract_layout(self, builder, semantic_frames, hand_geometry):
        import dataclasses as D
        with _Alias(builder): lay = super()._extract_layout(builder, semantic_frames, hand_geometry)
        back = {v: k for k, v in _Alias.M.items()}; f = lambda t: tuple(back.get(n, n) for n in t)
        return D.replace(lay, hands=tuple(D.replace(h, arm_joint_names=f(h.arm_joint_names)) for h in lay.hands), scalar_joints=D.replace(lay.scalar_joints, names=f(lay.scalar_joints.names)))

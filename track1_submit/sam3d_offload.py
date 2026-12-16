# SAM 3D Objects với "offload": mọi model con (pipeline.models[*], condition_embedders[*], depth_model) để ở CPU,
# chỉ chuyển lên GPU trong lúc được gọi (__call__), xong trả về CPU + empty_cache → đỉnh VRAM ≈ model lớn nhất + activation.
# Chạy trong container v2d_sam3d, cùng tham số với v2d.sam3d.lib.image_to_mesh:
#   docker run ... -v <dir chứa file này>:/s v2d_sam3d python /s/sam3d_offload.py --image_path ... (như image_to_mesh)
import sys, runpy, torch
import v2d.sam3d.lib.image_to_mesh as itm
_orig = itm._get_pipeline
def _hook(mod, name):
    def pre(m, args, kwargs=None):
        m.to("cuda")
    def post(m, args, out):
        m.to("cpu"); torch.cuda.empty_cache()
    mod.register_forward_pre_hook(pre); mod.register_forward_hook(post)
def _get_pipeline(weights_dir):
    first = itm._pipeline is None; p = _orig(weights_dir)
    if first:
        mods = {}
        for k, v in getattr(p, "models", {}).items():
            if isinstance(v, torch.nn.Module): mods[f"models.{k}"] = v
        for k, v in (getattr(p, "condition_embedders", {}) or {}).items():
            if isinstance(v, torch.nn.Module): mods[f"cond.{k}"] = v
        dm = getattr(p, "depth_model", None)
        if isinstance(dm, torch.nn.Module): mods["depth_model"] = dm
        elif dm is not None and isinstance(getattr(dm, "model", None), torch.nn.Module): mods["depth_model.model"] = dm.model
        for k, v in mods.items():
            n = sum(x.numel() for x in v.parameters()); v.to("cpu"); _hook(v, k); print(f"[offload] {k}: {n/1e6:.0f}M tham số → CPU", flush=True)
        torch.cuda.empty_cache(); print(f"[offload] VRAM sau khi đẩy về CPU: {torch.cuda.memory_allocated()/2**30:.2f} GiB", flush=True)
    return p
itm._get_pipeline = _get_pipeline
sys.argv[0] = itm.__file__
import argparse
_parse = argparse.ArgumentParser.parse_args
src = open(itm.__file__).read(); main_part = src[src.index('if __name__ == "__main__":'):].replace('if __name__ == "__main__":', "if True:", 1)
exec(compile(main_part, itm.__file__, "exec"), itm.__dict__)
print(f"[offload] VRAM đỉnh do PyTorch cấp: {torch.cuda.max_memory_allocated()/2**30:.2f} GiB", flush=True)

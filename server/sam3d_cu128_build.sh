#!/usr/bin/env bash
# Build image SAM 3D Objects cho RTX 5090 (CUDA 12.8 / arch 12.0) từ Dockerfile của NVIDIA, không sửa repo NVIDIA (lab_3).
# Đổi: torch 2.7.1+cu128, kaolin/cumm cu128, cumm + spconv biên dịch từ nguồn với CÙNG pybind11 2.13.6 (≥ 2.12 vì NumPy 2) (PyPI không có spconv cu128; trộn với wheel cumm thì lệch ABI pybind11, import lỗi), pytorch3d bật CUDA, bỏ flash-attn (chỉ A100/H100 dùng).
#   nohup bash ~/v2d/server/sam3d_cu128_build.sh > ~/v2d/m3/outputs/sam3d_build.log 2>&1 &
set -euo pipefail
M=$HOME/v2d/video_to_data/reconstruction/modules; D=$HOME/v2d/tmp/sam3d_cu128.Dockerfile
python3 - $M/v2d_sam3d/docker/Dockerfile $D <<'P'
import re,sys
s=open(sys.argv[1]).read()
def r(a,b):
    global s; assert a in s,a; s=s.replace(a,b)
r("pytorch/pytorch:2.5.1-cuda12.4-cudnn9-devel","pytorch/pytorch:2.7.1-cuda12.8-cudnn9-devel"); r("torch-2.5.1_cu124","torch-2.7.1_cu128")
r('TORCH_CUDA_ARCH_LIST="8.0 8.6 8.9 9.0"','TORCH_CUDA_ARCH_LIST="8.9 12.0"')
r('RUN pip3 install "git+https://github.com/facebookresearch/pytorch3d.git"','RUN FORCE_CUDA=1 TORCH_CUDA_ARCH_LIST="8.9 12.0" pip3 install --no-build-isolation "git+https://github.com/facebookresearch/pytorch3d.git@v0.7.9"')
r("RUN pip install cumm-cu124 spconv-cu124",'''RUN pip install pccm ccimport "pybind11==2.13.6" ninja wheel "setuptools<80" fire sympy
RUN git clone --depth=1 --branch v0.8.2 https://github.com/FindDefinition/cumm /tmp/cumm && cd /tmp/cumm && CUMM_DISABLE_JIT=1 CUMM_CUDA_VERSION=12.8 CUMM_CUDA_ARCH_LIST="8.9;12.0" pip install . --no-build-isolation --no-deps
RUN git clone --depth=1 https://github.com/traveller59/spconv /tmp/spconv && cd /tmp/spconv && SPCONV_DISABLE_JIT=1 SPCONV_FORCE_BUILD_CUDA=1 CUMM_CUDA_VERSION=12.8 CUMM_CUDA_ARCH_LIST="8.9;12.0" pip install . --no-build-isolation --no-deps''')
s,n=re.subn(r"RUN pip install packaging && \\\n\s+MAX_JOBS=4 pip install flash-attn[^\n]*\n","",s); assert n==1
s+="\nRUN apt-get update && apt-get install -y libusb-1.0-0 libgomp1 && rm -rf /var/lib/apt/lists/*\n"   # open3d cần libusb; để lớp cuối cho khỏi build lại
open(sys.argv[2],"w").write(s)
P
docker build --progress=plain -t v2d_sam3d:latest -f $D $M
docker run --rm --gpus all --entrypoint python v2d_sam3d:latest -c "
import torch,spconv.pytorch as sp
x=sp.SparseConvTensor(torch.rand(50,8).cuda(),torch.cat([torch.zeros(50,1),torch.randint(0,16,(50,3))],1).unique(dim=0).int().cuda()[:50] if False else torch.stack([torch.zeros(50),torch.arange(50)//16,torch.arange(50)%16,torch.arange(50)%7],1).int().cuda(),[16,16,16],1)
print(torch.__version__,sp.SparseConv3d(8,8,3).cuda()(x).features.sum().item(),sp.SubMConv3d(8,8,3).cuda()(x).features.shape);import kaolin,pytorch3d.ops,nvdiffrast.torch;import v2d.sam3d.lib.image_to_mesh,sam3d_objects.pipeline.inference_utils;print('GPU_OK')"
echo BUILD_DONE

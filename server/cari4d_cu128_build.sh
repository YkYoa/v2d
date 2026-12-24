#!/usr/bin/env bash
# Build image CARI4D cho RTX 5090 (Blackwell, cần CUDA 12.8 / arch 12.0) từ Dockerfile gốc của NVIDIA, không sửa repo NVIDIA (lab_3).
# Đổi: torch 2.7.1+cu128, kaolin cho torch 2.7.1, TORCH_CUDA_ARCH_LIST thêm 12.0, bỏ TensorRT (CARI4D không dùng), kèm bản vá centroid inf.
#   nohup bash ~/v2d/server/cari4d_cu128_build.sh > ~/v2d/m3/outputs/cari4d_build.log 2>&1 &
set -euo pipefail
M=$HOME/v2d/video_to_data/reconstruction/modules; D=$HOME/v2d/tmp/cari4d_cu128.Dockerfile
sed -e 's#pytorch/pytorch:2.5.1-cuda12.4-cudnn9-devel#pytorch/pytorch:2.7.1-cuda12.8-cudnn9-devel#' -e 's#torch-2.5.1_cu124#torch-2.7.1_cu128#' \
    -e 's#TORCH_CUDA_ARCH_LIST="8.0 8.6 8.9 9.0"#TORCH_CUDA_ARCH_LIST="8.9 12.0"#' -e '/libnvinfer-bin/d' -e 's# "tensorrt-cu12==10.7.0.post1"##' \
    -e 's#^ENV PIP_CONSTRAINT=.*#RUN sed -i "s/^torch==.*/torch==2.7.1/;s/^torchvision==.*/torchvision==0.22.1/" /workspace/v2d_cari4d/lib/pip-constraints.txt\n&#' \
    -e 's#^\(RUN cd /workspace/v2d_foundation_pose/lib/FoundationPose/bundlesdf/mycuda \&\& \)#\1sed -i "s/\\.type()/.scalar_type()/" common.cu \&\& #' \
    -e '0,/pybind11 --branch\|pybind\/pybind11/s#^RUN cd / \&\& git clone --depth=1 --branch v2.10.0#ENV CMAKE_POLICY_VERSION_MINIMUM=3.5\n&#' \
    $M/v2d_cari4d/docker/Dockerfile > $D   # CMake 4 của image mới từ chối pybind11 cũ → POLICY_VERSION_MINIMUM
grep -nE "^FROM|kaolin|ARCH_LIST|nvinfer|tensorrt|constraints" $D | cut -c1-160
docker build --progress=plain -t v2d_cari4d:cu128base -f $D $M
A=$HOME/v2d/cari4d_lfs_assets; sed 's#v2d_cari4d:orig#v2d_cari4d:cu128base#' $A/Dockerfile > $HOME/v2d/tmp/cari4d_patch.Dockerfile
docker build --progress=plain -t v2d_cari4d:latest -f $HOME/v2d/tmp/cari4d_patch.Dockerfile $A
docker run --rm --gpus all --entrypoint python v2d_cari4d:latest -c "import torch,pytorch3d.ops,nvdiffrast.torch as dr;x=torch.rand(1,9,3).cuda();print(torch.__version__,torch.cuda.get_arch_list(),pytorch3d.ops.knn_points(x,x).dists.sum().item());dr.RasterizeCudaContext();import kaolin;print('GPU_OK')"
echo BUILD_DONE

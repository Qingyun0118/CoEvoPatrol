#!/usr/bin/env bash
# 在仓库内构建 Garden 服务、海况插件和三维回放工具，隔离训练环境。
set -euo pipefail
cd "$(dirname "$0")/../.."
prefix="$PWD/Results/vrx/garden"
build="$PWD/Results/vrx/build"
if [[ ! -x "$prefix/bin/xacro" ]]; then
    CONDA_PKGS_DIRS="$PWD/Results/vrx/pkgs" conda create -y --no-default-packages \
        -p "$prefix" --override-channels -c conda-forge libgz-sim7=7.6 xacro=2.2 python=3.11 'eigen<4'
fi
"$prefix/bin/python" experiments/vrx/prepare_model.py "$build/wamv.urdf"
cmake -S experiments/vrx -B "$build" -DCMAKE_PREFIX_PATH="$prefix" \
    -DCMAKE_BUILD_TYPE=Release -DCMAKE_POLICY_VERSION_MINIMUM=3.5
cmake --build "$build" --parallel 2

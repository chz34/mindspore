# 独立部署与团队复现

本页补充 [README](README.md) 的运行包、数据和启动步骤。网络入口与38份配方在本目录；
模型、Trainer和并行实现由固定版本的HyperParallel提供，必须单独获取并editable安装。
本用例不包含MS/Adapter兼容性补丁；运行失败时应提交真实堆栈，由对应产品修复。

## 1. 准备运行包和代码

需要Linux aarch64、Python 3.11、8张空闲Ascend卡及匹配硬件的CANN/FLA算子包。
MindSpore wheel须从[quick_next](https://gitcode.com/c_34/mindspore/tree/quick_next)构建，
包含内嵌`mindspore.msadapter`。基点是[f2f61d0](https://gitcode.com/c_34/mindspore/commit/f2f61d0a7dbc09c68dde8e96cb7aee679492a47e)；
也可使用明确记录的后续修复提交。MS编译和系统依赖准备由对应源码的构建流程负责，不在网络用例中修改构建配置。
记录实际源码完整SHA、wheel SHA256、CANN版本与硬件型号；构建目录不等同于已安装的Python包。

以下命令使用新目录，避免覆盖已有实验。`MS_WHEEL`和`MS_SOURCE_SHA`必须填写该运行包的真实信息。

```bash
export ROOT=/data/$USER/xing4-baseline-new
mkdir -p "$ROOT"/{sources,logs,data,runs}
git clone --branch codex/xing4-route2-baseline \
  https://gitcode.com/Margaret_wangrui/mindspore.git "$ROOT/sources/baseline"
# 用例合入quick_next后，可直接将BUNDLE指向该分支checkout中的同一目录。
export BUNDLE="$ROOT/sources/baseline/tests/st/networks/xing4_route2"
git clone https://github.com/xingleixu123/hyper-parallel-personal.git "$ROOT/sources/hyper-parallel"
git -C "$ROOT/sources/hyper-parallel" checkout --detach ff1a4ab0dcd94de743ea4f9701835acd12244f67
export HP_SRC="$ROOT/sources/hyper-parallel"
export MS_WHEEL=/absolute/path/to/mindspore.whl
export MS_SOURCE_SHA='<wheel对应的源码完整SHA>'
export CANN_HOME=/usr/local/Ascend/ascend-toolkit/latest
python3.11 -m venv "$ROOT/venv"
```

下载受限时可传输源码及匹配架构的wheel，但HP必须保留Git提交元信息，LFS文件须与固定提交指针一致。
4个Host跨EP case需要另一个HP固定提交，按`cases.json`和[版本说明](README.md#代码仓与构建版本)准备。

## 2. 安装与导入检查

```bash
source "$ROOT/venv/bin/activate"
unset PYTHONPATH PYTHONHOME
export PYTHONNOUSERSITE=1
python -m pip install "$MS_WHEEL"
python -m pip install 'numpy==1.26.4' 'ml_dtypes==0.5.4' 'transformers==5.21.0' \
  'huggingface-hub==1.31.0' 'tokenizers==0.23.3' 'datasets==5.2.0' \
  PyYAML pybind11 psutil tqdm safetensors einops packaging requests urllib3 expecttest
python -m pip install --no-deps 'torchdata==0.11.0'
python -m pip install --no-deps -e "$HP_SRC"
make -B -C "$HP_SRC/hyper_parallel/data/indexed/csrc" PYTHON="$(command -v python)"
# 替换为从算子提供方取得的完整wheel路径；例如950DT使用匹配的A5包。
python -m pip install --no-deps /absolute/path/to/flash_linear_attention_npu_a5.whl
source "$CANN_HOME/set_env.sh"
python -m pip freeze > "$ROOT/logs/runtime-freeze.txt"
python -m pip check > "$ROOT/logs/pip-check.txt" 2>&1
python "$BUNDLE/check_environment.py" --output "$ROOT/logs/environment-01.json"
```

FLA来源参考[原运行包](https://github.com/xingleixu123/hyper-parallel-personal/releases/tag/xing41-pr81-ff1a4ab0-host-depth)，
其参考版本为`26.10.0+feature`；替换包须另记版本和哈希，不表示自动对齐原实现。
`torchdata`/FLA元数据要求原生`torch`/`torch-npu`，路线2使用内嵌代理，`pip check`可能报告这两类声明缺口。
保留输出，不为消除提示安装原生Torch覆盖路线2；其余缺失或版本冲突应补齐。
运行所需te/tbe来自匹配版本的官方CANN环境，不引入旧独立MSAdapter路径。

预检按MS→内嵌Adapter→Torch→HP→Trainer顺序导入，失败返回非零并记录堆栈。
通过只代表导入，不代表Trainer构造或Ascend运算通过。修复后使用新的报告文件名重跑。

## 3. 数据、预检和八卡执行

```bash
export DATA_PREFIX="$ROOT/data/synthetic_xing4"
python "$BUNDLE/make_synthetic_data.py" --output-prefix "$DATA_PREFIX"
export PYTHON="$ROOT/venv/bin/python"
export MS_BUILD_ID="$MS_SOURCE_SHA:$(sha256sum "$MS_WHEEL" | cut -d' ' -f1)"
bash "$BUNDLE/run_xing4.sh" --hp-source "$HP_SRC" --data-prefix "$DATA_PREFIX" \
  --run-root "$ROOT/runs/adamw-01" --ms-build-id "$MS_BUILD_ID" --steps 2 --dry-run
bash "$BUNDLE/run_xing4.sh" --hp-source "$HP_SRC" --data-prefix "$DATA_PREFIX" \
  --run-root "$ROOT/runs/adamw-01" --ms-build-id "$MS_BUILD_ID" --steps 2
```

默认case为`129/adamw-bias-off/fsdp8`，两步联调仍保持原八卡、六层、H3584/S4096及各训练分支。
不传`--steps`则运行原30步。启动器要求8卡健康且无可见进程；忙卡退出75，记录`BLOCKED_RESOURCES`，不启动worker。
这是启动时快照检查，不是设备预留服务。被拦截或失败后选新的run-root，不覆盖原输出。

合成输入是2048条、每条4097个int32 token，最后一个为eod=2，其余在[4,131072)；
匹配HP的MMIDIDX v1协议，并生成bin/idx哈希。用于功能联调，不代表真实语料质量或路线1数值对齐。
第5步保存策略、恢复命令及验收门槛见[README](README.md)。

## 4. 失败信息与交接

提交问题时附`environment-*.json`、`runtime-freeze.txt`、`pip-check.txt`、wheel SHA256、
case的`manifest.json/config.yaml/resource-at-launch.log`及worker堆栈。
区分依赖安装、接口导入、资源拦截、模型构造和训练阶段；正式修复后以新run-root重跑。

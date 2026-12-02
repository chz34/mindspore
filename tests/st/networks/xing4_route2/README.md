# Xing4 路线2网络联调基线

需求与联调跟踪：[c_34/mindspore issue #1](https://gitcode.com/c_34/mindspore/issues/1)。

**首次部署请先看[独立部署与团队复现](DEPLOYMENT.md)**：包含代码获取、运行包要求、独立venv、
内嵌Adapter导入预检、合成输入及八卡启动命令。用例入口在本仓，实际网络/Trainer仍依赖固定HP源码。

## 背景与范围

MS3.0 内部联调需要一个团队可复跑的原始网络入口，承接此前的算子/模块穿刺，
推动已发现问题的产品修复和完整训练验证。本用例调用 HP 原始 `TextTrainer` 和
`hyper_parallel.models.xing41.modeling_xing41.build_model`，通过内嵌 MSAdapter 在 Ascend 上执行。

- MS 基线：[quick_next f2f61d0](https://gitcode.com/c_34/mindspore/commit/f2f61d0a7dbc09c68dde8e96cb7aee679492a47e)。
- 训练源码：[HP PR81 ff1a4ab0](https://github.com/xingleixu123/hyper-parallel-personal/commit/ff1a4ab0dcd94de743ea4f9701835acd12244f67)。
- 4 个 Host 跨 EP case 使用 [PR85 27b4fe8e](https://github.com/xingleixu123/hyper-parallel-personal/commit/27b4fe8eadc739079ca305da4fe2dcf9119806bb)。
- [38 份原 YAML 归档](https://github.com/xingleixu123/hyper-parallel-personal/tree/8b1bdf181960feb570a9ce3e1ad108409929a1b0/examples/training_demo/xing41/verified/ff1a4ab0)。
- [原运行包](https://github.com/xingleixu123/hyper-parallel-personal/releases/tag/xing41-pr81-ff1a4ab0-host-depth)。

`recipes/` 保留原文件；`cases.json` 的 39 个 case 对应 38 个 YAML，其中同一 mHC 基线有两个来源记录。
本提交提供联调入口，不宣称任何路线2完整配方已经通过。启动返回成功也不自动表示数值验收通过。

## 代码仓与构建版本

| 组件 | 固定版本、来源与用途 |
| --- | --- |
| MindSpore 联调仓 | [c_34/mindspore quick_next](https://gitcode.com/c_34/mindspore/tree/quick_next)，本方案基于 [f2f61d0a7dbc09c68dde8e96cb7aee679492a47e](https://gitcode.com/c_34/mindspore/commit/f2f61d0a7dbc09c68dde8e96cb7aee679492a47e) |
| 启智 MSAdapter 上游基线 | [OpenI/MSAdapter 202968fb389d26693bbcd7845a36b96a39a8cedc](https://openi.pcl.ac.cn/OpenI/MSAdapter/commit/202968fb389d26693bbcd7845a36b96a39a8cedc)，2026-11-25 的 master 固定提交 |
| 内嵌 Adapter 合入 | [0b63f5e0b96e12e083bc66bb7df685cb38882add](https://gitcode.com/c_34/mindspore/commit/0b63f5e0b96e12e083bc66bb7df685cb38882add) 的提交说明明确记录上述启智 SHA；后续 [d8d948fa9765fd4c454d09e5cde80b233ccc6b97](https://gitcode.com/c_34/mindspore/commit/d8d948fa9765fd4c454d09e5cde80b233ccc6b97) 接通 MindSpore 命名空间。实际联调使用 quick_next 随包实现，不能与独立启智安装混用 |
| HyperParallel 主训练源码 | [PR81](https://github.com/xingleixu123/hyper-parallel-personal/pull/81)，固定 [ff1a4ab0dcd94de743ea4f9701835acd12244f67](https://github.com/xingleixu123/hyper-parallel-personal/commit/ff1a4ab0dcd94de743ea4f9701835acd12244f67) |
| Host 跨 EP 源码 | [PR85](https://github.com/xingleixu123/hyper-parallel-personal/pull/85)，4 个 case 固定 [27b4fe8eadc739079ca305da4fe2dcf9119806bb](https://github.com/xingleixu123/hyper-parallel-personal/commit/27b4fe8eadc739079ca305da4fe2dcf9119806bb)，以 cases.json 为准 |
| 配方归档 | [8b1bdf181960feb570a9ce3e1ad108409929a1b0](https://github.com/xingleixu123/hyper-parallel-personal/commit/8b1bdf181960feb570a9ce3e1ad108409929a1b0)，此提交用于配方来源，不作为训练源码版本 |
| 联调用例实现 | [Margaret_wangrui/mindspore 的 codex/xing4-route2-baseline](https://gitcode.com/Margaret_wangrui/mindspore/tree/codex/xing4-route2-baseline)，从上述 quick_next 固定点创建 |

参考运行包的 Python=3.11.18、Transformers=5.21.0、CANN=9.2.0/9.2.1，
FLA wheel=26.10.0+feature（源码 `ccaed06323db64bb635ab90c8c95db473587592e`）。
[参考环境说明](https://github.com/xingleixu123/hyper-parallel-personal/blob/d4992407d1305752ed2a4f7b0a77e690634ad185/examples/training_demo/xing41/README.md)
记录原包安装来源；这些是路线1参考版本，路线2需记录实际 CANN/FLA 包、硬件型号和 wheel 哈希，不能据此直接宣称兼容。
后续每轮明确记录 MS 构建 SHA/wheel 哈希、HP 修复提交、数据哈希；同名分支更新不自动改变已验收基线。

## 默认网络与扩展配方

默认 `129/adamw-bias-off/fsdp8` 对应 `six-layer/adamw-bias-off/fsdp8`：

| 项目 | 设置 |
| --- | --- |
| 源层索引 | `[0,1,2,3,4,11]`，4 KDA + 2 DSA；2 Dense + 4 MoE |
| 主链 | token → Embedding → 六层混合 Decoder → Final Norm → LM head → 分块 CE |
| 残差与辅助训练 | mHC 四流；另有 1 层 MLA MTP；MTP loss 0.1、DSA loss 0.1、MoE aux 0.0005 |
| 模型维度 | hidden 3584、vocab 131072、32 heads；Dense 9216、MoE 1024 |
| 专家 | 64 routed + 1 shared，top-k 4；默认关闭 Router expert bias |
| 精度 | 初始化 FP32；参数 BF16、归约 FP32；YAML 指定参数保持 FP32 |
| 输入 | sequence 4096、global batch 8、micro batch 1、seed 1234 |
| Attention | KDA AscendC、DSA CANN；MLA NoPE，DSA 索引器 RoPE 单独保留 |
| 优化器/损失 | AdamW、FP32 主参数、rank_average、CE chunk 512、Embedding/head 不绑权 |
| 并行与运行 | 单机 8 卡 FSDP，DP/EDP shard 8；30 步；按原发布包观察器仅保存 B5 |

模型结构由 `model.json` + YAML 覆盖 + 源层索引共同确定，不能仅读取 JSON 的默认层数。
四层 Host 配方的索引为 `[0,1,2,11]`，3 KDA + 1 DSA、2 Dense + 2 MoE，另有 MLA MTP。

按以下顺序增加覆盖，全部使用同一启动入口：

1. 默认纯 AdamW/bias-off：先打通共同主干与训练更新。
2. `129/mhc/fsdp8`：逐头 Muon + AdamW、QK clip、Router bias。
3. `129/attnres/fsdp8`：AttnRes AscendC，MTP 使用 plain 残差。
4. Device Engram 与 Host Engram：从 `--list` 选择各自连续基线，覆盖 Sinkhorn/SparseAdam。
5. `201/host6-joint/base`：六层 Host、TP2/SP + CP2 + EP2、选择性重算，作为广覆盖目标。
6. 各组同布局/跨布局恢复、全重算、HSDP 与 150 步长跑。

Host joint 不覆盖 AttnRes 或 Device Engram；模块覆盖也不等于 38 个配方逐项验收。
每个恢复 case 必须先生成 `source_case` 指定的同组第 5 步状态，不能混用优化器或模型的 checkpoint。

## 环境与输入

在 Linux Ascend 环境安装上述 quick_next（或其明确记录的修复提交）构建的 whl。
内嵌入口是 `mindspore.msadapter`；worker 必须先加载该入口再导入 Torch/HP。
使用与硬件型号匹配的 CANN、KDA FLA AscendC wheel，以及 DSA/mHC 等所需算子。
原参考为 910B3/B4；在 950DT 等其他硬件上运行时需选择对应算子包，FLA A2/A5 包不能互换。

HP 使用独立 checkout 和 editable 安装：

```bash
python3 -m pip install --no-deps -e "$HP_SRC"
make -B -C "$HP_SRC/hyper_parallel/data/indexed/csrc" PYTHON="$(command -v python3)"
```

沿用固定 HP 提交的依赖要求，包含 PyYAML、Transformers 及其原生数据读取依赖。
启动器会核验 worker 的实际 HP 导入路径。正式修复需提交到 HP 适配分支，并用
`--hp-revision <完整SHA>` 显式指定；不接受未提交的 tracked 修改。

输入为预分词索引数据 `DATA_PREFIX.bin/.idx`，原 `Xing41MFRecordDataset`、collate 与 batch 入口负责
构造 input_ids、labels、position_ids 和 loss mask。标签移位及压缩 attention metadata 沿用原数据链。
pad=3、eod=2、vocab=131072；数据必须与原索引格式兼容，不能用任意二进制文件代替。
原数据不随仓库分发，可使用合规的同格式数据进行功能联调；与路线1精度比较时必须使用相同样本字节及初始状态。
启动器计算 bin/idx 的 SHA256。随机种子相同不能保证两框架初始权重完全相同。

`assets/engram-small.json` 保存真实小表定义，原始大表不属于本批小表验收。

## 执行

以下命令在本目录执行，需先确认所指定的 8 张卡空闲；脚本不会终止其他训练任务。
`--ms-build-id` 填实际安装包的源码提交及 wheel SHA256（来源声明，worker 另记录实际模块路径/版本）。

```bash
bash run_xing4.sh --list
bash run_xing4.sh --hp-source "$HP_SRC" --data-prefix "$DATA_PREFIX" \
  --run-root /data/xing4-ms/baseline-01 --ms-build-id '<commit>:<wheel-sha256>' --dry-run
bash run_xing4.sh --hp-source "$HP_SRC" --data-prefix "$DATA_PREFIX" \
  --run-root /data/xing4-ms/baseline-01 --ms-build-id '<commit>:<wheel-sha256>'
```

`--dry-run` 核验文件、HP 提交和恢复依赖，输出最终配置与 msrun 命令，不导入 MS/HP、不申请设备。
正式执行使用 `msrun` 的模块入口和 `--join=True`，绑定 8 个 worker，保留退出码。
可用 `--devices 0,1,2,3,4,5,6,7 --port 8118` 指定设备和端口。
`--steps 2` 为短步诊断，仍保留八卡、原维度和后端，不计为原 30 步配方通过。
`--resume-from /absolute/checkpoint/global_step_5` 可用于同配置的新 run-root 续跑。
其他 case 用 `--case <cases.json中的键>`；默认按其原依赖在同一 run-root 寻找 checkpoint。
已有 case 输出目录会拒绝覆盖；不同独立连续基线应使用不同 run-root。

原 YAML 保持不变，运行时仅把模型/数据/缓存/checkpoint 路径改为绝对路径，
并应用显式步数/恢复参数；生效配置、原配方哈希、原始及适配 HP 提交均写入 manifest。
连续基线采用原发布包的 B5 保存日程：委托原 CheckpointerCallback 在第 5 步保存，
后续仅等待保存完成。否则原 YAML 的 save_total_limit=1 会使第 30 步覆盖 B5，导致恢复 case 无法执行。
该回调包装只控制保存时机，不改模型、更新或 checkpoint 内容；manifest 显式记录此项。
当前未提供单卡缩维配置，避免把不满足内核约束的通用缩维当作原配方执行。

## 结果、验收与后续修复

每个 case 生成 `config.yaml`、`manifest.json`、`logs/` 和每个 rank 的 `worker_N.json`。
失败记录区分 Adapter/HP 导入、配置、Trainer 构造和训练阶段，保留原始堆栈。
`TRAIN_RETURNED` 只表示 Trainer 正常返回，`numerical_acceptance` 保持 `NOT_RUN`。

团队验收应逐级记录：

1. 8 个 worker 确认运行在内嵌 Adapter/MS Ascend；网络按目标 YAML 构造。
2. 完成前向、反向和真实更新；检查主 loss/MTP/DSA/MoE aux、梯度和参数/优化器状态。
3. 连续训练保存 B5，独立进程恢复，对齐第 6 步及后续至第 30 步的输入、loss 和状态。
4. 同输入、同初始权重的路线1/路线2数值对照；阈值按模块、精度及基准另行确定。
5. 依赖基线后逐项扩展并行、恢复和 150 步稳定性，逐份回填 38 配方矩阵。

本入口不注入穿刺用 monkey patch；已知失败应保留堆栈并关联问题，修复提交后重跑相同 case。

扩展时增加原 YAML 与 `cases.json` 条目（原源码 SHA、输出目录、source_case、恢复路径），
共用运行器；如需缩维或改算法，另建有来源说明的 case，并记录全部差异。
修改 MS/Adapter 的修复进入对应产品模块，修改 HP 的修复保留在 HP 适配分支。

## 本次实现验证

2026-12-02：38 份 YAML、model.json、cases.json 与两份小表资产均与已核验原包逐字节一致。
离线使用文件夹具和模拟 Git 元信息检查了 39 个 case 的生效配置、恢复依赖与启动参数，
并检查重复卡、错误 HP 提交、非法步数、缺失 checkpoint、覆盖已有输出的五类拒绝路径，共 44 项通过。
另以模拟原生回调验证 1～30 步只在第 5 步调用保存、结束时等待完成。
Python 编译、CLI help、Bash 语法检查通过。
这些是脚本与配置验证，未执行 Ascend 训练、真实 checkpoint IO 或数值对齐，整网状态仍待联调。

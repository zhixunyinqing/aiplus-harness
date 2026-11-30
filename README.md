# aiplus-harness

"智训引擎"工业模型自进化赛题的 Harness 方案（最终版 R16）。镜像内提供
`describe` / `train` / `predict` 三个固定入口，在授权预算内对 CPU 工业模型做多轮续训、
验证与产物选择。

## 目录

```text
app/
  harness.py               固定入口（describe / train / predict）
  contest_submission.py    平台回调：一轮训练 + 提交候选 + 预测
  contestlib/
    decision.py            组织上下文、解析平台模型返回的 JSON 决策
    runner.py              单次续训：用本轮决策真实训练并评测
    memory.py              C 跨阶段公开训练样本回放（只存公开训练数据）
    drift.py               训练/验证分布漂移统计
    state.py               跨轮 records、检查点与回放缓存读写
  baselines/               父模型定义、数据读取、训练与预测实现
sdk/                       contest_harness SDK 1.0.4（构建镜像时安装）
Dockerfile.rebuild         基于已验收镜像覆盖 /app 的增量构建文件
tools/                     SwanLab 记录、PyTRIO 评测、SFT 数据构造与训练脚本
experiments/               试运行记录与微调日志（finetune-log.md）
local_check.py             本地回环自检（A/B/C、桩模型或 PyTRIO 真模型）
```

## 方案要点（R16）

1. 每轮把数据集、指标方向、历史 before/after、尝试记录与漂移摘要发给平台模型，
   得到唯一的 `epochs` / `learning_rate` 与说明；用该配置从父检查点真实续训一次，
   候选验证值优于父产物时推进，否则保留父产物。不设 epochs 下限、不多组搜索、
   不逐 epoch 选点、不覆盖模型输出。
2. A/B 路径与试运行 #11 完全一致；R16 只在 C 增加训练侧处理：
   训练结束后用训练集按工况拟合带岭正则的输出残差（6 个工况、258 个系数），
   公开训练集跨阶段变化时混入最多 8,192 条历史公开训练样本；
   每轮训练/验证数据只解析一次并复用。回放缓存只保存公开训练样本。
3. 训练异常时保留父产物并正常 `finish`；平台测量值才是唯一分数来源，
   选择理由写入 `finish` 与 `records.json`。

## 构建镜像

```sh
# 从已验收的 aiplus-harness:0.1 派生，只覆盖 /app
docker build -f Dockerfile.rebuild --platform linux/amd64 -t aiplus-harness:r16 .
docker run --rm aiplus-harness:r16     # 输出一行 describe JSON
docker save -o harness-r16.tar aiplus-harness:r16
```

## 本地校验

仓库内不包含赛题数据包。默认读取 `Desktop/AI+/数据包A`、`数据包B_extracted`、
`数据包C_extracted`；也可把数据包路径作为第三个参数传入。

```sh
python local_check.py A 1          # 子命令：数据集、轮数、可选数据包路径
python local_check.py B 4
python local_check.py C 2 "<绝对路径>/数据包C_extracted"
LOCAL_MODEL=pytrio python local_check.py A 1   # 用真实 Qwen 驱动
```

## 已核对的指标

- A / B：R16 与试运行 #11 在同一父检查点与配置下验证指标、checkpoint SHA 逐位相同。
  试运行 #11 隐藏结果：A Accuracy 0.885796 / Macro F1 0.880521（第 10 轮产物）；
  B MAE 226.29045 / RMSE 318.692078（第 9 轮产物）。
- C：公开验证 RMSE 52.8686 → 49.3807（R11 同配置 51.8762），残差 6 工况 / 258 系数；
  容器内（Python 3.12 / numpy 1.26.4）与本地结果一致。最终隐藏指标以试运行 #16 报告为准。

## 提交信息

- 镜像：`harness-r16.tar`（65,977,856 字节），镜像 ID
  `sha256:1ffca142f36ca344f643ecb546634b2a35d9b904b4a9a99e84d586bcb5b1ecbf`，
  SHA-256 `2e3d7084bb67325d1c1adb2f0e0c9fca075f0aae01c1e9ebcb4124bd7e6643a2`
- 源码：https://github.com/zhixunyinqing/aiplus-harness（master，R16 提交）
- 实验记录：https://swanlab.cn/@1839229675/aiplus-harness
  （运行记录 https://swanlab.cn/@1839229675/aiplus-harness/runs/efhtxlik）
- 文档：`docs/作品文档.pdf`、`docs/系统运行说明.pdf`（源文件为同名 .md）

历史材料（r12/r15 试验及构建说明）保留在 `docs/r12-model.md`、`BUILD.md` 与
`Dockerfile.r12` 中，仅作过程记录；最终提交以 R16 镜像与源码为准。

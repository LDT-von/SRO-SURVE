# BLCA 病理槽读取与预后增益实验

以 [SRO-SURVE 基线提交](https://github.com/LDT-von/SRO-SURVE/commit/fdc88e73bc10a9ee21fc356ae31b959ac3462d54) 为起点。5090 端实现并运行下列 16 组，将代码和汇总回执推送到本分支 `codex/blca-slot-routing`。第一轮统一在 fold 0 完成全部方法。

## 5090 快速启动

先在 5090 仓库目录拉取本分支。以下命令使用服务器上的实际 BLCA 文件路径。已有按本分支准备并标记为 UNI 的全量缓存时，可以直接使用该缓存。

```bash
python -X utf8 -B scripts/prepare_sro_surv.py \
  --feature-encoder uni \
  --clinical-csv "$BLCA_CLINICAL_CSV" --rna-csv "$BLCA_RNA_CSV" \
  --signature-csv "$BLCA_SIGNATURE_CSV" --split-csv "$BLCA_FOLD0_CSV" \
  --features-root "$BLCA_UNI_FEATURES" --prepare \
  --output-root local_evidence/blca_uni_fold0
```

先用合成数据检查服务器环境，示例覆盖 MESH 的训练与评估求解。

```bash
python -X utf8 -B scripts/run_reconstructed_slotspe.py --smoke --experiment-arm B7
```

下面每条命令都可独立使用一张卡，两个进程共用缓存和输出根目录，各自写入独立的臂目录。单卡时省略 `--arms`，同一个命令会依次跑完整 16 组。

```bash
python -X utf8 -B scripts/run_blca_slot_routing_suite.py run \
  --prepared-root local_evidence/blca_uni_fold0 --suite-root local_evidence/blca_slot_routing \
  --device cuda:0 --arms A0 A1 A2 A3 B0 B1 B2 B3

python -X utf8 -B scripts/run_blca_slot_routing_suite.py run \
  --prepared-root local_evidence/blca_uni_fold0 --suite-root local_evidence/blca_slot_routing \
  --device cuda:1 --arms B4 B5 B6 B7 B8 B9 B10 B11
```

脚本接着跑时会核对并跳过已完成的臂。若有中途失败的臂，先将失败臂输出另行保留，再重跑该臂。全部完成后，用与训练环境一致的设备汇总并回放检查点。

```bash
python -X utf8 -B scripts/run_blca_slot_routing_suite.py summarize \
  --prepared-root local_evidence/blca_uni_fold0 --suite-root local_evidence/blca_slot_routing \
  --device cuda:0 --output evidence/blca_slot_routing/comparison.json

python -X utf8 -B scripts/run_blca_slot_routing_suite.py legacy-replay \
  --device cuda:0 --output evidence/blca_slot_routing/legacy_mean_replay.json
```

`summarize` 验证 30 轮回执、模型初始化、缓存和划分身份后生成 `comparison.json` 和 `comparison.md`。历史冻结回放需要旧五折的本地缓存和 best 检查点，路径沿用历史回放脚本中的映射。由服务器检查发布文件后推送 `evidence/blca_slot_routing/`。

## 问题

1. 现有 SRO 在用于报分的 best 检查点降低了多少病理槽同读？
2. 局部槽向量之间的差异对生存预测有多少贡献？
3. 某种局部分工能否在相同患者上超过全局均值和随机分槽？

## 共享协议

- 数据为 BLCA DSS、fold 0、seed 3。只用来源可核验的 UNI 1024 维特征。开跑前检查特征编码器、缓存 manifest、分折和原始有效 patch 数。缓存须保存用于全量验证的有效 patch。
- 训练对每名患者每轮无放回随机抽取最多 4096 个 patch，少于 4096 时全用。验证每名患者使用全部有效 patch，可逐患者运行。各臂共用患者顺序和 patch 抽样序列，路由专用随机数与抽样独立。
- 沿用 `ReconstructedSlotSPE` 的当前 RNA 分支、融合、三项重建监督、删失处理和生存损失。三项重建为病理自重建、组学自重建、病理到组学重建。各臂共享参数从同一份初始权重复制，宽度、优化器和训练批量一致。任何共用配置调整都须记录并应用到全部组。
- 每组 30 epoch。每轮保存开发验证指标，按 `完整模态 NLL + 0.5 × 重建组学 NLL` 最低选 `best.pt`，同分取较早轮次。另存第 30 轮 `last.pt`。分数、风险定义和 NLL 的实现都复用同一份代码。
- 基线版本的特征准备及验证入口见 [缓存准备](scripts/prepare_sro_surv.py) 和 [训练入口](scripts/run_reconstructed_slotspe.py)。先核对并补齐 UNI 与全 patch 验证，再冻结这次的实现版本。旧的 UNI2-h 五折记录供回放诊断，本次以 A0 和 A1 的同协议重跑作分数基线。 [旧五折回执](evidence/slot_reading_redundancy_20261130/README.md)

## 16 个训练组

A 组沿用 8 个病理槽和每槽 10 次更新。B 组保持 8 个病理槽位置，其中 1 个固定为全局汇总，其余 7 个做局部读取，每个竞争局部槽更新 10 次。全局汇总取同一病理投影后有效 patch 的均值。B 组关闭 SRO 和 A3 锚点。除 B11 的加性残差外，各组沿用同一融合和生存读出。论文方法是以当前模型为骨架的接入实现。

| 组 | 改动 | 对照 |
|---|---|---|
| A0 原始竞争 | 原始病理槽竞争，关闭 SRO、槽表示惩罚和锚点。 | 当前架构基线 |
| A1 当前 SRO | 在 A0 上用已发布配置，病理和组学均在 10 轮采集 SRO，每侧权重 0.10，margin 0.90，warmup 5 epoch。 | A0 |
| A2 槽表示去相似 | 在 A0 上对末轮病理槽向量加余弦惩罚。对同一患者非对角槽对取 `relu((cos - 0.90) / 0.10)^2` 的均值，按患者均值汇总，权重 0.10，沿用 5 epoch warmup。 | A0 |
| A3 患者内锚点 | 在 A0 上按患者内 UNI 特征选 patch 锚点，把用于槽读取的锚点先验施加到 10 轮，运行前将固定强度写入配置。 | A0 |
| B0 全局均值 | 8 个病理槽位置均用同一全局向量。 | 局部槽的增量基线 |
| B1 全局与原始竞争 | 1 个全局向量及 7 个常规竞争槽。 | A0、B0 |
| B2 全局与随机分槽 | 对 B3 的 7 行软掩码施加同一个患者内 patch 列置换，保留先验覆盖量和重叠度。其余读取代码与 B3 相同。 | B3 的形态对应对照 |
| B3 GENESIS-V2 | 用剩余覆盖和独立随机优先级依次选 6 个真实 patch 种子。用 UNI 特征距离核分配软覆盖，第 7 个掩码用剩余覆盖。每轮把掩码乘入正常读取概率并按有效 patch 归一化。 [原文 §3.1](https://proceedings.neurips.cc/paper_files/paper/2021/file/43ec517d68b6edd3015b3edc9a11367b-Paper.pdf) | B1、B2 |
| B4 串行读取 | 按槽串行，每个槽完成 10 次更新后再更新下一槽，剩余证据恒为 1。槽顺序策略、温度和代码与 B5 相同。 | B5 的串行对照 |
| B5 Houba | 在 B4 上使用剩余证据。读取 logits 加 `gamma * log(e)`，键和值也从证据缩放后的 token 投影。每槽完整更新后以它的最终读权重 `a` 更新 `e = max(e * (1 - a^2), eps)`。每位患者初始化 `e = 1`，训练槽顺序由独立随机流置换，验证固定槽顺序。 [原文算法 1](https://arxiv.org/html/2605.02323v1) | B4 |
| B6 Sinkhorn | 用现有匹配 logits 的负值作为成本，固定槽和有效 patch 边际，算传输计划后按槽归一化。成本扰动、边际、精度和最终传输求解设置与 B7 一致。 | B7 的传输对照 |
| B7 MESH | 在 B6 的成本上增加 4 步熵优化，每步 5 次 log-Sinkhorn。用 FP32 内层求解，保留外层到原始成本的梯度。评估时也运行内层熵优化，实际记录边际残差。 [原文](https://proceedings.mlr.press/v202/zhang23ba/zhang23ba.pdf) · [作者代码](https://github.com/davzha/MESH) | B6 |
| B8 MMP | 仅用训练患者的 UNI patch 拟合 7 个形态原型。以此初始化患者内 GMM，使用每个有效 patch 的软归属作为各轮读取先验。 [原文 §3.1.1](https://arxiv.org/html/2407.00224v1#S3.SS1.SSS1) | B1、B0 |
| B9 PIBD | 在 B8 的读取先验上乘入用训练患者的事件时间区间和删失状态学习的原型匹配评分。推理只用 patch 与训练得到的原型计算软权重，覆盖全部有效 patch。 [原文 §3.2](https://arxiv.org/html/2401.01646#S3.SS2) | B8 |
| B10 DP-VIB | 从训练患者的全局病理表征出发，利用删失感知生存 NLL 和变分正则学习潜变量，再用这些训练潜变量拟合 GMM，初始化局部原型。局部 patch 通过同一编码空间匹配原型。 [期刊原文](https://www.sciencedirect.com/science/article/pii/S1361841526004305) | B8 |
| B11 加性槽读出 | 复用 B8 局部分组与三项重建。生存读出用全局病理表征和当前可用的 RNA 视图算基础 hazard logits，加上 7 个局部槽经同一个小头生成的残差均值。另回放残差归零。 [Additive MIL §2.2](https://proceedings.neurips.cc/paper_files/paper/2022/file/82764461a05e933cc2fd9d312e107d12-Paper-Conference.pdf) | B8、B0、同检查点残差归零 |

在预检结束时冻结各臂的可执行配置，包括先验强度、温度、EM 与 Sinkhorn 迭代数以及额外预训练轮数。若以前的 SRO margin 0.50 或 0.10 已经有回执，可以作为补充材料并标明其实际编码器、分折和 patch 协议。

## 预检和回放

1. 对每个 reader 做短 bag、单有效 patch、重复特征、padding 不变性及前反向测试。保留原有 mask，padding 权重为零。预检最长 WSI 的全 patch 验证；记录耗时和峰值显存。MESH 在验证的外层 `no_grad` 中局部启用梯度完成内层求解。
2. 复用旧五折检查点和原各折缓存，在相同评估输入、随机流和模态下做冻结回放。在首次消费病理 reader 输出前，将该患者的 8 个槽向量全部换成患者内槽均值。记录原结果与干预结果的风险 logits 差、C-index 差、NLL 差。 [现有回放入口](scripts/replay_slot_reading_diagnostics.py)
3. 对新实验的 best 和 last 回放。B 组将局部槽替换为同一患者的全局向量。B11 另外把显式残差归零。比较同一患者、同一检查点的预测，记录仅病理和完整模态下的变化。
4. 记录病理槽真实更新所使用的读取概率。逐头汇总前排除 padding，按有效 patch 归一化，计算第 1 至 10 轮的 BC。A 组用 8 个槽，B 组用 7 个局部槽之间的有效槽对。B0 的局部位置是全局副本，标为全局对照。空槽和只有一个有效 patch 的患者单列，记录活跃槽数及 BC 可评估人数。

## 推送内容

主表每臂一行，列出 best epoch、仅病理 C-index、完整模态 C-index、末轮 `BC >= 0.99` 的槽对比例、末轮槽向量平均余弦。完整回执另列 best 和 epoch 30 的三种视图、NLL、每轮得分、BC 轨迹及干预差值。三种视图为实测 RNA、病理重建 RNA、仅病理。若使用患者级配对重采样计算区间，在服务器完成，只发布汇总。

把实现代码、每组配置、预检结果、缓存和划分哈希、30 轮日志、聚合诊断及主表推到本分支，在执行回报中给出完整 commit SHA。患者级数据、特征缓存、检查点和患者标识留在服务器。

fold 0 用于选模和开发验证。读权重重叠下降说明减少同读，冻结回放衡量当前读出对槽差异的依赖，相对 B0 与 B2 的配对预后指标用来判断局部槽的增量。

## 追加按 value 分区的实验

在 `codex/value-content-slots` 的仓库根目录运行。用原 16 组的 UNI fold 0 缓存及 A0、A1、B8 检查点。入口核对缓存、训练回执、选模和检查点，继续使用 seed 3、batch size 8、训练 patch 上限 4096 及完整验证 bag。两个新组共用患者分区、共同槽初态、RNA 随机流及原有损失。`value_interval_read` 保留 GRU 与残差 MLP 的输出，`value_interval` 在同一个位置启用内容写回。

    python -X utf8 -B scripts/run_blca_value_interval_experiment.py all \
      --prepared-root /data1/SRO-SURVE/local_evidence/blca_uni_f0_prepared \
      --historical-root /data1/SRO-SURVE/local_evidence/blca_slot_routing_uni_f0 \
      --output-root local_evidence/blca_value_interval_fold0 \
      --device cuda:0 --torch-threads 8

入口也接受 `check`、`train` 和 `replay`，分别用于预检、跑两个新组和回放五组。每组用最低的实测组学验证 NLL 加 0.5 倍重建组学验证 NLL 选择 best，同分取较早轮次。回放 best 和第 30 epoch，逐个检查点比较原样、八槽均值广播及每轮的全 patch 均匀读取。B8 的原生非循环全局槽单独记录，其他七槽保留实际循环轨迹。汇总报告中包含各轮有效组数、BC、内容及状态距离和余弦，以及各读出的 NLL 和 C-index。报告在输出目录的 `replay/comparison.md` 和 `replay/comparison.json`，每个患者的十轮 `A/U/S` 留在被 Git 忽略的输出目录。完整多头读取记录可能占用数十 GB，实际大小取决于各患者的有效 patch 数与压缩率。

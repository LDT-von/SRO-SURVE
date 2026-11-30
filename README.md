# SRO-Surv

Slot Read Overlap Regularization for Survival Prediction. The default configuration applies SRO to all 10 slot iterations in both histopathology and omics, with margin 0.90. The weight for each modality ramps to 0.10. Existing SRO configs without `read_loss_modalities` still apply SRO to histopathology only.

From this folder:

```powershell
python -X utf8 -B scripts/run_sro_surv.py
python -X utf8 -B scripts/check_sro_surv.py
```

The first command prints the configuration. The second runs a small synthetic integration check. Add `--device cuda:0` to the second command for the CUDA check.

- Model and training engine: `research_models/sro_surv/`
- Default configuration: `configs/sro_surv_v1.json`
- Explicit no-SRO control: `configs/scaled_slot16_v2.json`
- [问题查找实验](PROBLEM_FINDING_EXPERIMENTS.md)
- Shared runtime and original SlotSPE source: `research_models/common_private_synergy/`, `slotspe_proof/`, and `third_party/SlotSPE/`
- Python dependencies: `requirements-audit.txt`. Use a compatible existing PyTorch environment.

Patient execution is opt-in via `--run --prepared-root <existing-prepared-directory> --output-root <fresh-directory>`. The prepared directory and source referenced by its configuration must be available and pass the recorded split and source checks. Run outputs must be kept inside this project's ignored `local_evidence/`. Use the source attribution in `NOTICE.md`. `SOURCE_SNAPSHOT.json` records export provenance and SHA-256 checksums.

Published run artifacts live in `evidence/`. Each subdirectory carries the metric report, the arm configurations, the run summaries and the full per-epoch receipts. Model checkpoints and prepared patient caches are excluded by `.gitignore` and are not published.

- Published redundancy comparison: `evidence/sro_redundancy_compare_20261130/`
- Published reconstruction arm comparison: `evidence/reconstruction_arms_20261130/`
- Published five-fold reconstruction results: `evidence/reconstruction_fivefold_20261130/`

The synthetic check verifies the implementation. The numbered experiments describe which behaviors were observed and which require patient validation.

## 全槽风险读出与缺失组学重建

新模型 `ReconstructedSlotSPE` 复用 SlotSPE 的槽更新、自注意力和迭代跨模态注意力。两个模态的自注意力都接收整组槽。每个槽为每个生存时间段输出一项风险 logit，再按槽加权求和。默认 `temporal` 模式把 20% 的权重均分给所有槽，其余权重按时间段学习。使用 8 个槽时，每槽在每个时间段的读出权重下限为 0.025。`mean` 和 `softmax` 分别提供均值和跨时间共享权重的对照。

缺失组学时调用 `model(patches, patch_mask=mask)`。模型让组学槽编码器读取病理 patch，再用 SlotSPE 原版重建头预测各通路的嵌入，随后将重建嵌入编码为组学槽。缺失预测以病理分支为基础，逐时间段调节重建组学分支和跨模态分支的风险贡献。训练同时监督配对、仅病理和模拟缺失的生存预测，并使用原版的三项重建损失。病理自重建在有效 patch 上计算余弦损失，组学自重建和病理到组学重建在通路嵌入上计算 MSE。两个自重建头都读取所属模态的全部槽，三项损失求和后默认乘以 0.01。SRO 默认监督真实病理和真实组学各 10 轮的读取权重。

下面的训练命令以本地 BLCA 示例缓存为例。`--prepared-root` 指向包含 `resolved_config.json` 和 `prepared/` 的目录。

```powershell
python -X utf8 -B scripts/run_reconstructed_slotspe.py --smoke
python -X utf8 -B scripts/run_reconstructed_slotspe.py --run --prepared-root "local_evidence/blca_uni_demo_20261126/data" --output-root "local_evidence/reconstructed_fold0"
```

训练入口支持 `--pooling temporal|mean|softmax`。用 `--cross-reconstruction-only` 运行只含病理到组学重建的对照。留出集报告同一批患者的完整模态、仅病理、重建组学及重建风险调节后的结果。

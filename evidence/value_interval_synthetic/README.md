# SRO-Surv 病理槽的逐轮内容写回

本原型在每轮 GRU 前用患者实际的 value 划分读取范围，在残差 MLP 后把本轮读取中的一个可测分量写回槽状态。对于有可分 value 区间的患者，可以给出每轮两槽内容距离和状态夹角的下界。常量输入只产生一个有效槽。实现沿用 SlotSPE 的病理 GRU 和既有生存头，新增 reader 没有额外可训练参数。本轮运行均使用人工输入。

## 从已发布的 BLCA 现象定位问题

实验代码为 1251399，十六组结果为其直接后继 81f34fa。两者的模型代码相同。结果口径是 BLCA DSS、UNI、fold 0、seed 3 的开发验证。A0、A1 的 best 都是训练 epoch 2，此时第 10 轮 BC ≥ 0.99 的槽对比例都是 100%，槽向量平均余弦为 0.9978、0.9979。这个统计阈值允许两行存在微小差异。把 A1 八槽换成患者自己的槽均值，完整模态 C-index 的变化为 0，平均绝对 logit 变化为 0.000425。epoch 30 相同干预的 C-index 变化为 −0.0646、平均绝对 logit 变化为 1.297671。同期 A1 完整模态验证 NLL 从 0.791839 升至 2.112008。B8 best 的平均 BC 0.1125、状态余弦 0.9970 都只统计七个局部槽，全局槽不参与。已有汇总没有定位差异究竟在哪一级消失。[十六组表及干预](../blca_slot_routing_20261130/tables/main_table.md) · [A1 原始汇总回执](../blca_slot_routing_20261130/receipts/A1_receipt.json)

固定一个患者，省略 batch 维。A0/A1 先用 WSI MLP 和 LayerNorm 得到 patch token。第 $t$ 轮、头 $h$、槽 $k$ 对 patch $n$ 有

$$
L^t_{hkn}=d^{-1/2}\langle W_{Qh}{\rm LN}(S_k^{t-1}),K_{hn}\rangle,\quad
A^t_{hk:}={\rm Norm}_{n}\!\left[M_n\{\operatorname{softmax}_{k}(L^t_{h:n})_k+\epsilon\}\right].
$$

这里 $d$ 是代码中的槽宽，$M$ 是有效 patch 掩码。每头内容 $U^t_{hk}=\sum_n A^t_{hkn}V_{hn}$，实际送入 GRU 的是 $U^t_k=W_o[U^t_{1k};\ldots;U^t_{Hk}]+b_o$。令 $G_k^t=\mathrm{GRU}(U_k^t,S_k^{t-1})$，原来的 $S_k^t=G_k^t+\mathrm{MLP}(\mathrm{LN}(G_k^t))$。B8 在上游原始特征上取得形态原型先验，把先验乘到局部读取上再按 patch 归一化，后续仍是同一类合头、GRU 和残差更新。[A0/A1 reader](../../research_models/sro_surv/reconstructed_slotspe.py) · [B8 更新](../../research_models/sro_surv/pathology_routing.py) · [形态先验](../../research_models/sro_surv/routing_priors.py)

- 各槽初态相同，则查询、各头读取、更新内容和下轮状态逐项相同，归纳得到十轮相同。原版使用共享高斯的独立采样，初态差异可以存在；共享循环没有保持这些差异的下界。“所有槽相等”是不变集合，是否吸引某个实际训练轨迹还取决于参数。
- 两条不同读取可有相同均值。例如两个不重叠的槽分别等权读 $\{-1,1\}$ 与 $\{-2,2\}$，BC 为 0 而 $U$ 均为 0。合头投影的零空间、GRU 的门控以及很大的共同分量也分别允许差异丢失或余弦趋近 1。
- SRO 先平均头，再选有效 patch、加 $\epsilon$、逐行重归一化，算 $B(p,q)=\sum_n\sqrt{p_n q_n}$。配对损失为 $[\max(B-m,0)/(1-m)]^2$。当 $p=q$ 时，$\partial B/\partial p_n=1/2$。归一化行的微扰满足 $\sum_n dp_n=0$，故 $dB=0$；另一行同理。每对都精确同读时 SRO 对 logits 的梯度为零，损失仍为 1。实码 float64 检查得到最大绝对梯度 0，给 logits 加幅度 0.1 的非对称扰动后为 0.0010405。该推导针对 SRO 的头均值分布，不能从头均值相同推出每头 $A_hV_h$ 相同。[SRO 实现](../../slotspe_proof/slot_diversity_losses.py)
- 完整模态的病理槽经病理自注意力，进入按生存区间加权的全槽池化。另一路用病理槽与组学槽做交叉注意力，对融合 token 求均值并线性映射，与组学风险、病理风险相加。因此干预须在病理自注意力和交叉注意力之前发生。原作者模型的 top-k 门控和此实验分支的全槽生存头需分别解释。[模型与干预入口](../../research_models/sro_surv/reconstructed_slotspe.py) · [实际生存池化](../../research_models/sro_surv/slot_pool.py)

## 原论文和作者实现如何处理这个问题

| 工作 | 实际干预的位置 | 对这个原型的启发 |
|---|---|---|
| Slot Attention、SlotSPE | 每槽随机初始化，随后做竞争读取、加权均值、共享 GRU 和残差 MLP；SlotSPE 另用重建和下游槽选择鼓励分工。 | 共享更新允许对称解。下游学习信号无法提供每轮写回的距离下界。[Slot Attention 论文](https://arxiv.org/abs/2006.15055) · [作者实现](https://github.com/google-research/google-research/blob/master/slot_attention/model.py#L64-L92) · [SlotSPE 论文](https://arxiv.org/abs/2512.01116) · [作者 reader](https://github.com/zylvemvet/SlotSPE/blob/main/models/slot_attention.py#L81-L104) |
| SA-MESH | 对带微小扰动的输运成本迭代降熵，打破相同查询的分配平局；作者仍用输运质量乘 value，再经 GRU 和 MLP。 | 说明如何让 $A$ 分开。取 $V=0$ 即知它无法单靠输运保证聚合内容不同。[ICML 原论文](https://proceedings.mlr.press/v202/zhang23ba.html) · [成本更新](https://github.com/davzha/MESH/blob/main/mesh.py#L35-L58) · [作者聚合](https://github.com/davzha/MESH/blob/main/slot_attention.py#L127-L184) |
| DIAS | 初步迭代后按槽状态的余弦做凝聚聚类，屏蔽重复槽，再让保留槽重新聚合。 | 直接检查 $S$，允许减少有效槽。若已有八个相同状态，合并可保留一个代表，恢复局部差异还需要回到输入取证。[原论文 §3.2](https://arxiv.org/html/2507.23755v1#S3.SS2) · [作者的掩码和循环接口](https://github.com/Genera1Z/DIAS/blob/main/object_centric_bench/model/dias.py#L12-L43) |
| EMA-Net | 每轮以输入的加权质心覆盖基并归一化，将更新后的基用于下一轮。 | 直接把输入内容写入下轮状态提供了先例；相同初始基仍可产生相同质心。本原型另外指定患者支持的分工规则，并保留 GRU 在其他方向的更新。[ICCV 原论文](https://arxiv.org/abs/1907.13426) · [作者 EMAU](https://github.com/XiaLiPKU/EMANet/blob/master/network.py#L199-L219) |

## 逐轮机制和条件

**分组只做一次。** 在患者有效 patch 上计算 $v_n=W_oW_V{\rm LN}(x_n)$，这里两个仿射变换都含实际偏置，$x_n$ 已经过病理编码器。令 $j$ 是 $v_n$ 取值极差最大的特征维，$q=e_j$。按 $x'_n=q^\top v_n$ 排序，对相邻值差大于 $\delta=0.05$ 的位置取最大的至多七个作为切点。特征平局取先出现的特征维，间隙平局取偏低的切点。相同取值归到同一组，不依赖 patch 顺序。令 $M$ 为有效组数。

**每轮仍重新读取。** 从相同的 $S^0_k=\mu$ 出发，对各头原生 QK logits 取平均，对本槽区间以外置 $-\infty$，在区间内沿 patch 做 softmax，得到 $A^t_k$。共享各头的读取行后，仿射合头与归一化均值可以交换，故在最终 value 空间直接计算 $U^t_k=\sum_n A^t_{kn}v_n$。GRU 与残差 MLP 给出候选 $H_k^t$，然后执行下式。区间固定，区间内的 patch 权重逐轮依赖真实回写的 $S^{t-1}$。

$$
\bar x=\frac1N\sum_n x'_n,\qquad R=\max_n|x'_n-\bar x|,\qquad
z^t_k=\rho\frac{q^\top U_k^t-\bar x}{\tau+R},\qquad
S_k^t=\sqrt d\left(z_k^t q+\sqrt{1-(z_k^t)^2}\,h_k^t\right).
$$

原型取 $\rho=0.8,\ \tau=1$。$h_k^t$ 是 $H_k^t$ 在 $q^\perp$ 上的单位投影；范数过小时使用所有槽共用的一个垂直单位向量，要求 $d\ge2$。保护坐标的数值来自当轮加权内容，其他方向由循环候选提供。$\tau$ 防止把任意微小波动归一到同一幅度，$\sqrt d$ 使状态有统一的范数。这一步写在下一轮查询之前，第十轮的同一个 $S^{10}$ 直接进入生存模型。[reader](../../research_models/sro_surv/value_interval_reader.py) · [模型接入](../../research_models/sro_surv/reconstructed_slotspe.py)

**逐轮下界。** 假定有效 value 有限，选出的两个非空区间按投影分开，相邻边界差为 $g>0$。令 $\ell$ 是较高区间，$k$ 是较低区间。归一化正权重的凸组合仍在各自区间内，故 BC 为 0，$q^\top(U_\ell^t-U_k^t)\ge g$。按构造 $|z|\le\rho<1$，$\|S\|=\sqrt d$，因而每一轮均有

$$
\|U_\ell^t-U_k^t\|\ge g,\quad
\|S_\ell^t-S_k^t\|\ge\sqrt d\,\frac{\rho g}{\tau+R},\quad
1-\cos(S_k^t,S_\ell^t)\ge\frac12(z_\ell^t-z_k^t)^2
\ge\frac12\left(\frac{\rho g}{\tau+R}\right)^2.
$$

这是实数运算下的结论，有限精度需要间隙超过舍入误差。它允许 GRU 对两槽产生完全相同的 $H$。原版从相同槽状态出发时的置换对称性，在这里由患者内容区间的低到高排序打破。把这些区间任意重标到槽位置会等量置换全部轨迹，无须槽编号嵌入。

**信息不足时。** $M=1+\min(7,\#\{\text{排序后的相邻间隙}>\delta\})$。恒定 value 或仅一个有效 patch 时 $M=1$。例如 $x'_n=0,0.04,0.08,\ldots$ 即使总跨度很大，也可以只有一组。原始特征的区别落在编码器或 value 投影零空间时同理。一维八个离散水平足以产生八组，矩阵秩不决定这个数量。为了接原来的固定八位置生存头，第 $k$ 个位置（从零计数）使用组 $\lfloor kM/8\rfloor$；副本从相同初态开始，每轮内容和状态逐项相同。各组副本数最多差一，既有头会感受到这个重复权重。不同有效组的统计去除副本；单组的成对指标记为不可定义。新 reader 接口也可导出全部八行用于核查。

**局限。** 间隙相对 $\tau+R$ 很小时，余弦上界可非常接近 1。一个离群 patch 也可以决定选轴和切点；这项几何保证没有鉴别组织类型或预后相关性的能力。患者间的“第 3 槽”可能对应不同特征轴。硬选轴和区间分配不传梯度，区间内注意力、实际 value 和连续写回参与反传。下一层若投影掉受保护方向，仍可能丢失这部分差异。对读出的利用程度须做配对干预。

## 十轮合成验证

CPU、float64、八槽、十轮。可控实验使用恒等的有效 value 映射、各区间两个不同 patch、真实多头 QK 和 GRU/MLP。保留原生随机初始化 value 投影的合成前向，以及完整模型的合成训练和 checkpoint 回放，分别检查真实路径能否运行。下表为异质输入。每一轮的有效组数都是 8，平均 BC 都是 0。恒定输入每轮只有一组，八位置的 $A,U,S$ 最大行差均为 0。[逐轮统计和对照](verification.json) · [完整数组及共同初态](ten_rounds.npz)

| 迭代 | 最小 U 距离 | 最小 S 距离 | S 平均余弦 | S 最大余弦 |
|---:|---:|---:|---:|---:|
| 1 | 0.50000 | 0.45220 | 0.84914 | 0.98722 |
| 2 | 0.49994 | 0.55006 | 0.77152 | 0.98109 |
| 3 | 0.49990 | 0.50617 | 0.76997 | 0.98399 |
| 4 | 0.49985 | 0.47333 | 0.80969 | 0.98600 |
| 5 | 0.49995 | 0.47199 | 0.81718 | 0.98608 |
| 6 | 0.49991 | 0.46102 | 0.79937 | 0.98672 |
| 7 | 0.49982 | 0.45580 | 0.77684 | 0.98702 |
| 8 | 0.49979 | 0.45620 | 0.74410 | 0.98699 |
| 9 | 0.49979 | 0.45888 | 0.69881 | 0.98684 |
| 10 | 0.49979 | 0.46225 | 0.65137 | 0.98665 |

- 固定相同 $A,U,H$，令 GRU 候选恒定。仅用分组读取时，末轮最小状态距离为 0、平均余弦为 1；加上内容写回后，最小距离为 0.40844、平均余弦为 0.87186。该对照直接定位写回的作用。
- 所有 value 在正交方向加同一个 1000，末轮 $U$ 平均余弦达到 0.9999985，最小 $U$ 距离仍为 0.49994。写回后 $S$ 平均余弦为 0.84781、最大余弦为 0.98788。反过来，异质输入保留 Q/K，只把 value 投影清零，十轮都只产生一个有效组。
- 更换共同初态后，十轮最小槽状态距离仍为 0.46186。打乱 patch 并还原读取列，十轮 $A,U,S$ 的误差小于 $10^{-14}$；打乱区间与槽行的对应再还原，可以恢复 $A,U,H,S$。三个有效组的同组副本逐项相同。
- 固定输入全局均值，改变内部各组的内容，最大 $|\Delta U|=0.15002$、$|\Delta S|=0.21758$。同一个输入在第 1、2 轮间的读取权重最大变化为 0.01197。十轮 280 个槽对的夹角下界逐对通过，最小余量为 0.00235。

## 生存头的配对回放

构造每对具有相同输入均值和组学的两个袋，让投影值更分散的一方在唯一时间段内发生事件，另一方随访至时间段末删失。固定 reader 和自注意力、交叉注意力，仅用 32 对人工袋拟合分支已有的病理 temporal pool。另生成 24 对进行验证，每次回放复用同一权重和组学初始化。病理输入映射设为恒等以便构造已知信号。[回放脚本](../../scripts/verify_value_interval_readout.py) · [回执](readout.json)

| 同一模型的病理输入 | 完整模态 NLL | 相对原样的平均绝对 logit 变化 | 每对高、低离散度完整 logit 的平均差 |
|---|---:|---:|---:|
| 原样八槽 | 0.01738 | 0 | 8.43882 |
| 第十轮八槽均值广播 | 1.65743 | 3.91386 | 0.61111 |
| 每轮只读全局均值 | 2.07935 | 4.21941 | 约 0 |

全局模式在每轮使用均匀 $A$，固定保护轴，沿用同一 GRU 和写回。这样即便两袋的最大极差落在不同轴，只要均值相同，病理分支也不能从选轴得到差异。均值替换保留了非线性编码后的一些离散度信号。NLL、病理 logits 和完整模态 logits 的配对变化说明这个已拟合的合成读出会用到槽间差异；这些数字只描述这个人工终点和同一头的回放，并非分别训练的全局基线性能。

## 复现

在本原型检出的仓库根目录运行。前两条写入本目录的合成证据，第三条只用临时生成的人工数据检查训练入口、反传与四路预测的 checkpoint 复现。原有十六组实验定义单独保留。

    python -X utf8 -B scripts/verify_value_interval_slots.py
    python -X utf8 -B scripts/verify_value_interval_readout.py
    python -X utf8 -B scripts/run_reconstructed_slotspe.py --smoke --experiment-arm value_interval --feature-encoder uni
    python -X utf8 -B -m pytest -q -p no:cacheprovider tests

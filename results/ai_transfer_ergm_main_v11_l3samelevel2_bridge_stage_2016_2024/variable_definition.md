# 四层分析框架说明（v11：GOF + 机制 + 动态演化）

## 样本与阶段

- 研究对象为“AI相关专利转让”样本，不等同于“AI核心专利”样本。
- 历史窗口输入为 `2011-2015` 及其后滚动年份。
- 主文阶段口径固定为：
  - `2016-2018`
  - `2019-2021`
  - `2022-2024`

## 本版本（v10）相对 v9 的四处修正

1. **`direct / bridge` 粒度对称化**：当发送方最细标签为二级、接收方仅在对应二级下有三级记录时，视为粗粒度桥接（`bridge`），与“发送方三级 → 接收方二级”的既有粗粒度桥接方向保持对称，不再记为 `direct`。
2. **历史负样本去反向**：构造负样本的“历史候选”集合仅保留历史上出现过的有向对 `(A, B)`，不再额外加入反向 `(B, A)`。否则反向会拉高负样本侧的技术相似度，从而系统性压低 `direct_share_std` / `bridge_share_std` 的系数。
3. **分层纠偏权重**：负样本分两个不相交层抽样（历史候选层、其余均匀层），各自按 `stratum_size / sampled_count` 赋权，近似 Horvitz-Thompson 无偏估计，而非两层共用单一纠偏分母。
4. **主体类型/省份按阶段滚动**：每个阶段使用“截至该阶段结束年”的数据独立重算 `actor_type` 与 `actor_province`，避免使用未来年份信息构造早期阶段的主体标签。

## 第一层：基础网络描述

- 阶段描述统计围绕网络规模、主体类型结构、六个有向主体通道、专利类型占比、AI 一级分类占比展开。
- 主体类型重点关注 `企业`、`学校`、`科研单位`，`其他` 仅作为背景结构保留。

## 第二层：稳定主模型

- 主模型使用六个有向异质主体组合控制：
  - `企业->学校`
  - `学校->企业`
  - `企业->科研单位`
  - `科研单位->企业`
  - `学校->科研单位`
  - `科研单位->学校`
- 同类流向和 `其他` 类型组合不单列，作为隐含基准。
- 专利类型不进入主模型主规格。

## 技术变量

- 技术画像优先使用 AI 三级分类标签；缺失三级标签时回退到二级分类标签。
- `direct_share` 表示发送方的最细技术标签在接收方历史画像中**同粒度直接重合**。
  - 发送 L3 命中接收 L3：`direct`。
  - 发送 L2 命中接收已显式出现的 L2：`direct`。
  - 发送 L2 仅命中“接收 L3 的父 L2”：记为 `bridge`（粗粒度桥接），而非 `direct`。
- `bridge_share` 只在“真正相邻”的标签对上计入：
  - 同一二级分类下相邻的三级标签；
  - 同一一级分类下相邻的二级标签；
  - 发送方三级 → 接收方对应二级（粗粒度桥接）；
  - 发送方二级 → 接收方仅含该二级下的三级记录（v10 新增的对称粗粒度桥接）。
- `break_share` 表示既不直接重合，也不存在上述相邻承接关系的断裂差异。
- 主模型使用 `direct_share_std` 与 `bridge_share_std`，`break_share` 作为隐含基准。
- 另加入 `sender_has_history` 与 `receiver_has_history` 控制，将任一方历史画像为空的情形从 `break_share` 基准中剥离出来。
- 只有在发送方和接收方都具备历史技术画像时，`direct / bridge / break` 三类技术关系才进行判定；否则三项技术关系都记为 `0`。

## 第三层与第四层

- 第三层将 `硬件平台 / 关键技术 / 通用技术` 视为扩散对象，先描述、后分组建模。
- 第四层对 `发明申请 / 发明授权 / 实用新型` 做描述统计与稳健性分析。

## v11 新增内容

### 拟合优度（GOF）

- `fit_stats_all_periods.csv` 追加以下列：
  - `mcfadden_r2`、`coxsnell_r2`、`nagelkerke_r2`：相对于加权"截距-only"基准的伪 R²。
  - `auc_roc`：加权 ROC AUC（rank-based，tie 以 0.5 处理）。
  - `brier_score`：加权均方预测误差。
  - `hosmer_lemeshow_chi2 / df / pvalue`：基于 10 等权分位分组的 HL 检验。
  - `ece`：十等权分位分组的期望校准误差。
  - `loglik_null`、`num_params`、`total_weight`：便于跨模型比较。
- `nested_lr_tests.csv`：对每个阶段做 Model0→Model1、Model1→Model2、Model2→Model3、Model3→Model4 嵌套似然比检验，列包括 `chi2 / df_diff / p_value`。

### 机制拆解：Model4 与通道 × 技术

- `Model4` = `Model3` + 6 个有向通道 × `direct_share_std` + 6 个有向通道 × `bridge_share_std`（共 12 个交互项）。解读："学校→企业" 通道上技术直接重合相对于桥接关系的额外提升是多少？"企业→企业" 等基准通道上技术关系是否仍起作用？
- `channel_tech_profile_by_stage.csv`：按"阶段 × 通道"汇总正边的：边数、直接/桥接/断裂原始份额均值、以及"直接主导/桥接主导/断裂主导"的占比。为 Model4 系数提供描述证据。

### 动态演化：边生命周期与 broker 变迁

- `edge_transition_overall.csv` / `edge_transition_by_channel.csv` / `edge_transition_by_tech_class.csv`：对相邻阶段对（A→B、B→C）分别计算每条正边的状态（新增 / 持续 / 消失），并按六类通道、按主导技术关系（direct/bridge/break/none）拆解。另追加 `persistence_rate` 行描述"同通道 / 同技术关系"下边的存续率。
- `broker_top50_by_stage.csv`：每阶段基于当期正边有向图，计算近似中介中心性（`networkx.betweenness_centrality` with k=500 抽样）与 in/out-degree，取 Top-50 broker 并附主体类型与主导一级分类。
- `broker_type_composition_by_stage.csv`：Top-50 broker 在主体类型（`FOUR_CLASS_TYPES`）与一级分类上的占比，用于观察 broker 结构是否从高校/科研单位逐步转向头部企业。

### 稳健性（`--robustness` 开关）

运行 `python3 fit_ai_transfer_ergm.py --output-dir <path> --robustness` 会在 `<path>/robustness/` 下生成：

- `sensitivity_coefficients.csv`：固定 Model3，对比 4 个配置（baseline、negative_ratio=3、=10、history_share=0.0）下的系数与 AUC/R²。
- `seed_all_coefficients.csv` / `seed_aggregate.csv`：seeds 42–46 下 Model3 的系数均值、SD、min/max。
- `placebo_shuffle_coefficients.csv` / `placebo_shuffle_fit_stats.csv`：将每个 actor 的技术画像随机调换后（保留"有无历史"，打乱技术内容）重跑 Model3；预期 `direct_share_std`、`bridge_share_std` 系数接近 0 且不显著。


## 本次附加口径：三级同二级桥接

- `bridge_mode=l3_same_l2` 下，`bridge_share` 仅保留一种情形：发送方技术标签与接收方技术标签均为三级标签，二者不完全相同，但隶属于同一二级分类。
- 发送方三级标签与接收方二级标签、发送方二级标签与接收方三级标签、二级分类相邻、三级标签相邻等原 v11 桥接情形不再计入 `bridge_share`，而是归入 `break_share`。
- `direct_share` 仍表示同粒度完全重合：三级命中三级或二级命中显式二级。

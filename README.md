# 中国 AI 专利转让网络研究项目

本项目围绕一个核心问题展开：**AI 技术是如何通过专利转让网络在不同主体之间流动扩散的**。  
这里的“扩散”不是抽象地讨论技术热度，而是把每一条专利转让关系都视为一次具体的技术流动事件，再从网络结构、主体通道、技术关系、技术方向和专利形态几个层面逐步回答问题。

当前项目的默认主线是：

1. 从中国专利转让全量数据中筛出“AI 相关专利转让”样本。
2. 用 `2011-2015` 作为历史窗口，为 `2016-2024` 的分析期构造主体技术画像。
3. 将主分析期统一划分为三个阶段：
   - `2016-2018`
   - `2019-2021`
   - `2022-2024`
4. 先做分阶段描述统计，明确网络规模、主体结构、转让流向、专利类型和 AI 一级分类结构。
5. 再用阶段化 ERGM 识别 AI 专利转让关系形成时，哪些主体通道和技术关系是稳定存在的。
6. 在总样本之外，再按 AI 一级分类和专利类型做分组对比，讨论不同“扩散对象”和不同“专利形态”的异质性。

这条动线对应的是一套四层分析框架，不是把所有变量一股脑塞进同一个模型里。

## 研究问题

本项目当前默认回答四组研究问题。

### 第一层：AI 专利转让网络本身长什么样

先不急着做因果解释，而是回答最基础的问题：

- `2016-2024` 的 AI 专利转让网络规模如何变化。
- 网络中的节点数量、边数量、密度如何变化。
- 企业、学校、科研单位在发送端和接收端的占比是否发生变化。
- 企业、学校、科研单位之间的有向流向结构是否存在明显方向性。
- 发明申请、发明授权、实用新型三类专利在不同阶段的占比如何变化。
- AI 内部的 `硬件平台 / 关键技术 / 通用技术` 三个一级分类在不同阶段的占比如何变化。

这一层的作用是给后面的机制分析提供背景，不直接承担主结论。

### 第二层：AI 专利转让关系形成时，是否存在稳定的主体方向性通道

这一层是主模型。核心问题是：

- AI 专利转让是否主要沿着某些固定的主体组合发生。
- 在控制网络结构项、地理临近、历史活跃度之后，`学校 -> 企业`、`科研单位 -> 企业` 之类的有向通道是否仍然显著。
- 技术变量在这些主体通道之外，能否提供额外解释。

这里的主解释对象首先是**主体类型通道**，技术变量是对通道机制的补充，而不是替代。

### 第三层：不同 AI 一级分类是否表现出不同的扩散路径

这一层不再把一级分类当普通控制变量，而是把它视为**扩散对象**本身。核心问题是：

- `硬件平台 / 关键技术 / 通用技术` 在哪个阶段更活跃。
- 它们分别通过什么主体组合扩散得更多。
- 它们更偏向哪一种专利类型。
- 它们内部的流通方向是否存在明显差异。
- 在描述统计基础上，这三个一级分类在主模型中是否表现出不同的技术机制。

因此，一级分类不是附属变量，而是异质性分析的主线之一。

### 第四层：不同专利形态是否改变 AI 技术扩散方式

这一层是稳健性与补充解释。核心问题是：

- 发明申请和发明授权的扩散机制是否一致。
- 实用新型是否表现出不同于发明类专利的转让逻辑。
- 主模型里的结论是否会因为专利形态不同而明显改变。

## 当前识别逻辑

项目当前的核心识别思路可以压缩成一句话：

**先识别谁在向谁转，再识别这些转让是不是发生在技术高度重合、技术近邻桥接，还是更远的能力差异之间。**

这里分两步。

### 第一步：主体方向性通道

主模型显式控制 6 个有向主体组合：

- `企业 -> 学校`
- `学校 -> 企业`
- `企业 -> 科研单位`
- `科研单位 -> 企业`
- `学校 -> 科研单位`
- `科研单位 -> 学校`

同类流向和 `其他` 类型组合不单列，作为隐含基准。

### 第二步：技术关系

技术变量不再使用“整体相似度 + 整体互补性”的旧口径，而改成更贴近扩散语义的三分法：

- `direct_share`
  - 发送方的最细技术标签在接收方历史画像中直接重合。
  - 解释为“直接相似”。
- `bridge_share`
  - 发送方标签不与接收方直接重合，但属于真正相邻的层级标签对。
  - 当前桥接只认：
    - 同一二级分类下相邻的三级标签
    - 同一一级分类下相邻的二级标签
    - 发送方只有三级、接收方只有对应二级的粗粒度桥接
  - 解释为“近邻承接”。
- `break_share`
  - 既不直接重合，也不存在上述相邻承接关系。
  - 解释为“远距差异”或“非邻近差异”。

主模型实际放入的是：

- `direct_share_std`
- `bridge_share_std`

`break_share` 作为隐含基准。

### 为什么还要加 `sender_has_history` 和 `receiver_has_history`

这是当前实现里非常关键的一步。

如果一方没有历史技术画像，那么“直接重合 / 桥接 / 断裂”的讨论本身就缺乏严格含义。  
所以当前默认实现中：

- `sender_has_history`
- `receiver_has_history`

都会进入主模型作为控制变量；并且**只有当发送方和接收方都具备历史技术画像时，才计算 `direct / bridge / break`**。否则三项技术关系都记为 `0`，由这两个历史控制项吸收。

这一步的作用是把“没有可识别技术基础”的情形从技术关系变量里剥离出去，避免把低信息样本误当成 `break` 基准。

## 数据口径

### 样本定义

本项目的研究对象是**AI 相关专利转让样本**，不是“AI 核心专利样本”。

筛选逻辑来自 [sorting_hierarchy.xlsx](/Users/1m/Desktop/情报年会/coding/sorting_hierarchy.xlsx)，核心是：

- 以 IPC 分类规则命中为主。
- 摘要关键词只作为补充保留依据。
- 维持宽口径 `AI-related` 规则，以保持跨期可比性。

### 时间口径

- 原始数据覆盖多年全量转让记录。
- 当前默认清洗输出为 `2011-2024`。
- 主分析期为 `2016-2024`。
- `2011-2015` 不直接进入主文回归展示，而是用于为 `2016` 起各阶段提供完整的 5 年历史窗口。

### 层级标签

清洗后的每条记录都会尽量生成：

- `AI一级分类tags`
- `AI二级分类tags`
- `AI三级分类tags`

建模时优先用三级标签构造主体技术画像；三级缺失时回退到二级标签。

## 项目结构

项目当前的核心文件非常少，主线主要围绕两个脚本展开。

```text
.
├── clean_ai_patent_transfer.py
├── fit_ai_transfer_ergm.py
├── sorting_hierarchy.xlsx
├── data/
│   ├── 中国专利转让全量数据/
│   ├── cleaned_relaxed_keyword_narrowipc_2011_2024/
│   └── ...
└── results/
    └── ai_transfer_ergm_main_v9_bridge_stage_2016_2024/
```

### [clean_ai_patent_transfer.py](/Users/1m/Desktop/情报年会/coding/clean_ai_patent_transfer.py)

负责从年度原始 Excel 中清洗出 AI 相关专利转让样本，并输出年度网络统计。

它主要完成四件事：

1. 读取 `data/中国专利转让全量数据/` 下的年度源文件。
2. 根据 `sorting_hierarchy.xlsx` 里的 IPC 规则识别 AI 相关记录。
3. 剔除非国内样本。
4. 生成按年保存的清洗数据、清洗统计和网络统计。

默认输出目录是：

- [data/cleaned_relaxed_keyword_narrowipc_2011_2024](/Users/1m/Desktop/情报年会/coding/data/cleaned_relaxed_keyword_narrowipc_2011_2024)

### [fit_ai_transfer_ergm.py](/Users/1m/Desktop/情报年会/coding/fit_ai_transfer_ergm.py)

负责整个四层分析框架的实现。

它主要完成五件事：

1. 读取清洗后的 `2011-2024` 样本。
2. 生成 `2016-2018 / 2019-2021 / 2022-2024` 三阶段描述统计。
3. 用滚动 5 年历史窗口构造主体技术画像和历史活跃度。
4. 跑全样本三阶段主模型。
5. 跑一级分类分组模型与专利类型稳健性模型。

默认输出目录是：

- [results/ai_transfer_ergm_main_v9_bridge_stage_2016_2024](/Users/1m/Desktop/情报年会/coding/results/ai_transfer_ergm_main_v9_bridge_stage_2016_2024)

## 技术路线

从实现角度看，整个项目的技术路线分成三段。

### 第一段：AI 样本清洗

清洗脚本会对每个年度文件执行如下流程：

1. 识别必要列，如 `申请人城市`、`受让人地址`、`IPC主分类号`、`IPC分类号`、`摘要文本`、`转让人`、`受让人`。
2. 用 `IPC主分类号` 识别 AI 规则命中；若主分类缺失，则回退到 `IPC分类号` 的首项。
3. 对国内样本做保留，剔除明显涉外地址。
4. 从 `sorting_hierarchy.xlsx` 中读取 `一级 / 二级 / 三级` 分类和 IPC 规则。
5. 对每条记录写出：
   - AI 层级标签
   - 是否国内样本
   - 是否命中 AI IPC
   - AI 命中关键词
   - AI 保留依据
6. 输出年度清洗结果和清洗汇总。

### 第二段：历史画像与阶段化 dyad 构造

建模脚本会先用 `2011-2015` 及其后滚动年份，为每个分析阶段构造历史状态。

对每个阶段：

1. 汇总阶段开始前 5 年的 AI 转让记录。
2. 为每个主体累积其历史技术画像。
3. 计算发送方和接收方的历史活跃度。
4. 构造阶段内的正样本边。
5. 采样负样本 dyad。
6. 对每个 dyad 计算：
   - 网络结构项
   - 主体类型组合
   - 地理临近
   - 历史活跃度
   - `sender_has_history`
   - `receiver_has_history`
   - `direct / bridge / break`

### 第三段：四层分析输出

建模输出分四层组织：

1. 全样本阶段描述统计。
2. 全样本阶段 ERGM 主模型。
3. 一级分类阶段描述统计和分组模型。
4. 专利类型阶段描述统计和稳健性模型。

## 四层输出文件怎么读

### 第一层：全样本阶段描述统计

在 [results/ai_transfer_ergm_main_v9_bridge_stage_2016_2024](/Users/1m/Desktop/情报年会/coding/results/ai_transfer_ergm_main_v9_bridge_stage_2016_2024) 下，第一层主要看：

- [network_descriptive_stats_by_stage.csv](/Users/1m/Desktop/情报年会/coding/results/ai_transfer_ergm_main_v9_bridge_stage_2016_2024/network_descriptive_stats_by_stage.csv:1)
  - 网络规模、节点数、边数、密度、平均入度、平均出度
- [node_type_composition_by_stage.csv](/Users/1m/Desktop/情报年会/coding/results/ai_transfer_ergm_main_v9_bridge_stage_2016_2024/node_type_composition_by_stage.csv:1)
  - 企业、学校、科研单位、其他在发送端和接收端的构成
- [directed_flow_shares_by_stage.csv](/Users/1m/Desktop/情报年会/coding/results/ai_transfer_ergm_main_v9_bridge_stage_2016_2024/directed_flow_shares_by_stage.csv:1)
  - 六类有向主体通道的边占比和记录占比
- [patent_type_shares_by_stage.csv](/Users/1m/Desktop/情报年会/coding/results/ai_transfer_ergm_main_v9_bridge_stage_2016_2024/patent_type_shares_by_stage.csv:1)
  - 发明申请、发明授权、实用新型占比
- [level1_shares_by_stage.csv](/Users/1m/Desktop/情报年会/coding/results/ai_transfer_ergm_main_v9_bridge_stage_2016_2024/level1_shares_by_stage.csv:1)
  - AI 一级分类占比和多标签占比

### 第二层：全样本主模型

主要看：

- [coefficients_all_periods.csv](/Users/1m/Desktop/情报年会/coding/results/ai_transfer_ergm_main_v9_bridge_stage_2016_2024/coefficients_all_periods.csv:1)
  - 三阶段所有模型系数
- [fit_stats_all_periods.csv](/Users/1m/Desktop/情报年会/coding/results/ai_transfer_ergm_main_v9_bridge_stage_2016_2024/fit_stats_all_periods.csv:1)
  - 收敛、AIC、BIC、梯度、条件数
- [tech_stats_all_periods.csv](/Users/1m/Desktop/情报年会/coding/results/ai_transfer_ergm_main_v9_bridge_stage_2016_2024/tech_stats_all_periods.csv:1)
  - 技术变量的均值、标准差和相关性
- [stage_sample_summary.csv](/Users/1m/Desktop/情报年会/coding/results/ai_transfer_ergm_main_v9_bridge_stage_2016_2024/stage_sample_summary.csv:1)
  - 每个阶段的样本规模和 dyad 数量

阶段明细则在：

- [period_2016_2018](/Users/1m/Desktop/情报年会/coding/results/ai_transfer_ergm_main_v9_bridge_stage_2016_2024/period_2016_2018)
- [period_2019_2021](/Users/1m/Desktop/情报年会/coding/results/ai_transfer_ergm_main_v9_bridge_stage_2016_2024/period_2019_2021)
- [period_2022_2024](/Users/1m/Desktop/情报年会/coding/results/ai_transfer_ergm_main_v9_bridge_stage_2016_2024/period_2022_2024)

### 第三层：一级分类异质性

总览文件：

- [level1_stage_summary.csv](/Users/1m/Desktop/情报年会/coding/results/ai_transfer_ergm_main_v9_bridge_stage_2016_2024/level1_stage_summary.csv:1)
- [level1_flow_stats_by_stage.csv](/Users/1m/Desktop/情报年会/coding/results/ai_transfer_ergm_main_v9_bridge_stage_2016_2024/level1_flow_stats_by_stage.csv:1)
- [level1_node_type_stats_by_stage.csv](/Users/1m/Desktop/情报年会/coding/results/ai_transfer_ergm_main_v9_bridge_stage_2016_2024/level1_node_type_stats_by_stage.csv:1)
- [level1_patent_type_stats_by_stage.csv](/Users/1m/Desktop/情报年会/coding/results/ai_transfer_ergm_main_v9_bridge_stage_2016_2024/level1_patent_type_stats_by_stage.csv:1)
- [level1_top_level2_by_stage.csv](/Users/1m/Desktop/情报年会/coding/results/ai_transfer_ergm_main_v9_bridge_stage_2016_2024/level1_top_level2_by_stage.csv:1)

分组模型目录：

- [hardware_platform](/Users/1m/Desktop/情报年会/coding/results/ai_transfer_ergm_main_v9_bridge_stage_2016_2024/hardware_platform)
- [key_technology](/Users/1m/Desktop/情报年会/coding/results/ai_transfer_ergm_main_v9_bridge_stage_2016_2024/key_technology)
- [general_technology](/Users/1m/Desktop/情报年会/coding/results/ai_transfer_ergm_main_v9_bridge_stage_2016_2024/general_technology)

### 第四层：专利类型稳健性

目录：

- [patent_type_robustness](/Users/1m/Desktop/情报年会/coding/results/ai_transfer_ergm_main_v9_bridge_stage_2016_2024/patent_type_robustness)

其中：

- [modeling_summary.csv](/Users/1m/Desktop/情报年会/coding/results/ai_transfer_ergm_main_v9_bridge_stage_2016_2024/patent_type_robustness/modeling_summary.csv:1)
  - 汇总三种专利类型是否成功建模
- `invention_application/`
- `invention_grant/`
- `utility_model/`

## 运行方法

### 1. 清洗 AI 相关专利转让样本

默认会处理 `2011-2024` 对应的年度源文件，并输出到默认目录：

```bash
python3 clean_ai_patent_transfer.py
```

如果只想处理指定年份：

```bash
python3 clean_ai_patent_transfer.py --years 2011 2012 2013 2014 2015 2016 2017 2018 2019 2020 2021 2022 2023 2024
```

如果想换一个输出目录：

```bash
python3 clean_ai_patent_transfer.py --output-subdir cleaned_relaxed_keyword_narrowipc_2011_2024
```

### 2. 跑三阶段主模型与扩展分析

默认读取：

- `data/cleaned_relaxed_keyword_narrowipc_2011_2024`

默认输出到：

- `results/ai_transfer_ergm_main_v9_bridge_stage_2016_2024`

运行方式：

```bash
python3 fit_ai_transfer_ergm.py
```

也可以手动指定输入输出目录：

```bash
python3 fit_ai_transfer_ergm.py \
  --input-subdir cleaned_relaxed_keyword_narrowipc_2011_2024 \
  --output-dir results/ai_transfer_ergm_main_v9_bridge_stage_2016_2024
```

可调参数包括：

- `--negative-ratio`
- `--degree-decay`
- `--esp-decay`
- `--seed`
- `--alpha`

## v11：拟合优度、稳健性、机制交互与动态演化

v11 在 v10 bug 修正的基础上，沿原四层框架做四项增量，产出均落在建模输出目录中，不改变已有 CSV 的列含义。

1. **拟合优度（GOF）**：`fit_stats_all_periods.csv` 追加 `mcfadden_r2 / coxsnell_r2 / nagelkerke_r2`、`auc_roc`、`brier_score`、`hosmer_lemeshow_chi2 / df / pvalue`、`ece`；另外新产 `nested_lr_tests.csv`，汇总每阶段 Model0→1→2→3→4 的嵌套似然比检验。各阶段 `period_*/` 内另有 `gof_model3_panel.png`（6 子图，含度分布与共享伙伴仿真带）；**论文插图更推荐**输出根目录的 **`gof_model3_combined_calibration_roc.png`**：三阶段合并在一张 2×K 图（上排校准、下排 ROC，K 为实际阶段数）。**中文标注**：在 macOS 上默认用 **Quartz** 位图，可显示中文；Linux 若未启用 Cairo 则图内为**英文**轴标题（可装 Noto/启用 Cairo 或事后用 Word 改）。可用环境变量 **`R_GOF_CJK_FONT`** 指定中文字体族名重试（与 `?png` 的 `family` 一致）。
2. **机制拆解**：新增 `Model4 = Model3 + 6 通道 × direct_share_std + 6 通道 × bridge_share_std`（共 12 个交互项），用于识别主体通道上技术关系作用的差异；并输出 `channel_tech_profile_by_stage.csv` 作为通道 × 技术的描述证据。
3. **动态演化**：输出边生命周期表 `edge_transition_overall.csv / edge_transition_by_channel.csv / edge_transition_by_tech_class.csv`，以及 `broker_top50_by_stage.csv` + `broker_type_composition_by_stage.csv`。后两张用 `networkx.betweenness_centrality(k=500)` 近似中介中心性，刻画每阶段关键中介主体的类型与一级分类构成变迁。
4. **稳健性**：新增 `--robustness` 开关，生成独立子目录 `robustness/`，内含：
   - `sensitivity_coefficients.csv`：baseline、`negative_ratio ∈ {3, 10}`、`history_share=0` 四组配置下 Model3 的系数对比（附 AUC/R²）。
   - `seed_aggregate.csv`（+ `seed_all_coefficients.csv`）：seeds 42–46 聚合 Model3 系数均值/SD。
   - `placebo_shuffle_coefficients.csv`：将每个 actor 的技术画像随机调换（保留"有无历史"，打乱技术内容）后的 Model3 系数，预期 `direct_share_std / bridge_share_std` 接近 0。

运行方式：

```bash
# 主跑（含 GOF、Model4、动态演化）
python3 fit_ai_transfer_ergm.py --output-dir results/ai_transfer_ergm_main_v11_gof_mech_dyn_stage_2016_2024

# 稳健性（参数敏感性 + 多 seed + placebo）
python3 fit_ai_transfer_ergm.py \
  --output-dir results/ai_transfer_ergm_main_v11_gof_mech_dyn_stage_2016_2024 \
  --robustness
```

## 依赖

Python 侧当前直接依赖：

- `pandas`
- `numpy`
- `openpyxl`
- `networkx`（v11 broker 动态演化使用）

另外，若系统装有 `Rscript` 和 `ggplot2`，脚本会自动生成模型校准图；没有也不会阻塞主结果输出。

## 当前默认结果线怎么理解

从当前代码和输出架构看，项目不再试图用一个巨型模型同时解释所有问题，而是采用“由外到内”的结构：

1. **先看网络长什么样。**
   看规模、密度、主体结构、主体流向、专利类型和一级分类分布。
2. **再看谁向谁转。**
   主模型首先识别稳定的主体方向性通道。
3. **再看这些转让是不是发生在技术重合、技术桥接还是更远差异之间。**
   技术变量只在双方都有历史画像时才有意义。
4. **最后才比较不同一级分类和不同专利形态。**
   这些属于异质性和稳健性分析，而不是主模型必须一次讲完的内容。

因此，整个项目的主线不是“找一个万能指标解释一切”，而是：

**先把 AI 技术流动的网络事实和主体通道识别清楚，再在这个基础上讨论技术关系、技术方向和专利形态如何改变扩散方式。**

## 进一步维护时需要注意的点

- `sorting_hierarchy.xlsx` 是样本识别和技术桥接判定的共同基础，修改它会同时影响清洗和建模。
- `AI一级分类tags / AI二级分类tags / AI三级分类tags` 是整个后续分析的关键字段，清洗阶段不要轻易改名。
- 当前主模型的技术变量含义，已经与早期版本不同，不能再用“整体技术相似度 / 整体互补性”的旧表述解释。
- `direct / bridge / break` 现在是建立在“双方都有历史技术画像”的条件上的；如果未来改动这一点，必须同步重写变量解释。

## 推荐阅读顺序

如果第一次接手这个项目，推荐按这个顺序看：

1. [README.md](/Users/1m/Desktop/情报年会/coding/README.md)
2. [clean_ai_patent_transfer.py](/Users/1m/Desktop/情报年会/coding/clean_ai_patent_transfer.py)
3. [fit_ai_transfer_ergm.py](/Users/1m/Desktop/情报年会/coding/fit_ai_transfer_ergm.py)
4. [data/cleaned_relaxed_keyword_narrowipc_2011_2024/cleaning_scope_note.md](/Users/1m/Desktop/情报年会/coding/data/cleaned_relaxed_keyword_narrowipc_2011_2024/cleaning_scope_note.md:1)
5. [results/ai_transfer_ergm_main_v9_bridge_stage_2016_2024/variable_definition.md](/Users/1m/Desktop/情报年会/coding/results/ai_transfer_ergm_main_v9_bridge_stage_2016_2024/variable_definition.md:1)
6. [results/ai_transfer_ergm_main_v9_bridge_stage_2016_2024/network_descriptive_stats_by_stage.csv](/Users/1m/Desktop/情报年会/coding/results/ai_transfer_ergm_main_v9_bridge_stage_2016_2024/network_descriptive_stats_by_stage.csv:1)
7. [results/ai_transfer_ergm_main_v9_bridge_stage_2016_2024/coefficients_all_periods.csv](/Users/1m/Desktop/情报年会/coding/results/ai_transfer_ergm_main_v9_bridge_stage_2016_2024/coefficients_all_periods.csv:1)

这条顺序基本对应项目自己的研究动线：先看口径，再看实现，再看事实，再看机制。

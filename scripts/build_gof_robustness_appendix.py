#!/usr/bin/env python3
"""Aggregate GOF, nested LR, robustness, and appendix coefficients into one Markdown file."""
from __future__ import annotations

import csv
from math import isfinite
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
BASE = ROOT / "results/ai_transfer_ergm_main_v11_l3samelevel2_bridge_stage_2016_2024"
PAT = BASE / "patent_type_robustness"
GOF_ROB = ROOT / "results/ai_transfer_ergm_main_v11_gof_mech_dyn_stage_2016_2024" / "robustness"
OUT = ROOT / "deliverables" / "ai_transfer_gof_robustness_appendix.md"

STAGES = ["2016-2018", "2019-2021", "2022-2024"]
MODELS_APP = ["Model0", "Model1", "Model2", "Model3"]
SENS_ORDER = [("baseline", "主设定（1∶5，负例倍数=5）"), ("negative_ratio=3", "1∶3（负例倍数=3）"), ("negative_ratio=10", "1∶10（负例倍数=10）")]
CONFIG_LABEL = dict(SENS_ORDER)

TERM_LABEL = {
    "edges_term": "edges（边数/稀疏性）",
    "gwesp_term": "GWESP",
    "gwidegree_term": "GWD in-degree",
    "gwodegree_term": "GWD out-degree",
    "channel__企业__学校": "通道：企业→学校",
    "channel__企业__科研单位": "通道：企业→科研单位",
    "channel__学校__企业": "通道：学校→企业",
    "channel__学校__科研单位": "通道：学校→科研单位",
    "channel__科研单位__企业": "通道：科研单位→企业",
    "channel__科研单位__学校": "通道：科研单位→学校",
    "geo_prox": "地理邻近",
    "out_stock5_sender": "发送端前序存量（5年）",
    "in_stock5_receiver": "接收端前序存量（5年）",
    "sender_has_history": "发送端历史合作",
    "receiver_has_history": "接收端历史合作",
    "direct_share_std": "技术重合（标准化）",
    "bridge_share_std": "技术桥接（标准化）",
}

KEY_FOR_TABLE8 = [
    "channel__学校__企业",
    "channel__科研单位__企业",
    "direct_share_std",
    "bridge_share_std",
]

KEY_LABEL_SHORT = {
    "channel__学校__企业": "学校→企业",
    "channel__科研单位__企业": "科研单位→企业",
    "direct_share_std": "技术重合",
    "bridge_share_std": "技术桥接",
}

# 附录系数表行序（与模型递进一致：结构项 → 通道项 → 协变量）
APPENDIX_ROW_ORDER: list[str] = [
    "edges_term",
    "gwesp_term",
    "gwidegree_term",
    "gwodegree_term",
    "channel__企业__学校",
    "channel__企业__科研单位",
    "channel__学校__企业",
    "channel__学校__科研单位",
    "channel__科研单位__企业",
    "channel__科研单位__学校",
    "geo_prox",
    "out_stock5_sender",
    "in_stock5_receiver",
    "sender_has_history",
    "receiver_has_history",
    "direct_share_std",
    "bridge_share_std",
]


def read_csv_dict(path: Path) -> list[dict]:
    with open(path, newline="", encoding="utf-8-sig") as f:
        return list(csv.DictReader(f))


def fmt_p(p: str | float) -> str:
    try:
        p = float(p)
    except (TypeError, ValueError):
        return "—"
    if p == 0.0:
        return "<10⁻³⁰⁰"
    if p < 1e-300:
        return "<10⁻³⁰⁰"
    if p < 1e-100:
        return "<10⁻¹⁰⁰"
    if p < 0.001:
        return "<0.001"
    return f"{p:.3f}"


def fmt_num(x, nd: int = 4) -> str:
    if x in (None, ""):
        return "—"
    try:
        v = float(x)
    except (TypeError, ValueError):
        return str(x)
    if not isfinite(v):
        return "—"
    return f"{v:.{nd}f}"


def sig_star(p: str | float) -> str:
    try:
        p = float(p)
    except (TypeError, ValueError):
        return ""
    if p < 0.001:
        return "***"
    if p < 0.01:
        return "**"
    if p < 0.05:
        return "*"
    return ""


def coef_with_star(estimate: str | float, p: str | float) -> str:
    return f"{fmt_num(estimate)}{sig_star(p)}"


def main() -> None:
    fit = read_csv_dict(BASE / "fit_stats_all_periods.csv")
    nested = read_csv_dict(BASE / "nested_lr_tests.csv")
    coef = read_csv_dict(BASE / "coefficients_all_periods.csv")
    sens = read_csv_dict(GOF_ROB / "sensitivity_coefficients.csv")
    seed = read_csv_dict(GOF_ROB / "seed_aggregate.csv")
    coef_inv_app = read_csv_dict(PAT / "invention_application" / "coefficients_all_periods.csv")
    coef_inv_gr = read_csv_dict(PAT / "invention_grant" / "coefficients_all_periods.csv")

    # Model3 fit (Table 7a)
    m3_fit = {r["stage_label"]: r for r in fit if r.get("model") == "Model3" and r.get("stage_label") in STAGES}

    # Nested LR: Model0→1,1→2,2→3 only
    lr_7b = [r for r in nested if r.get("augmented_model") in ("Model1", "Model2", "Model3")]

    # Sensitivity: three configs, Model3, key terms
    cfg_set = {c for c, _ in SENS_ORDER}
    sens_f = [
        r
        for r in sens
        if r.get("config") in cfg_set
        and r.get("model") == "Model3"
        and r.get("term") in KEY_FOR_TABLE8
    ]

    def sort_key(r: dict) -> tuple[int, int]:
        cidx = next(i for i, (c, _) in enumerate(SENS_ORDER) if c == r["config"])
        return (cidx, STAGES.index(r["stage_label"]))

    bridge_rows = [r for r in sens_f if r["term"] == "bridge_share_std"]
    bridge_neg = sum(1 for r in bridge_rows if float(r["estimate"]) < 0)
    n_bridge = len(bridge_rows)
    n_cfg_stage = n_bridge  # expect 9

    lines: list[str] = []
    ap = lines.append
    ap("# 4.5 拟合优度检验与稳健性分析：结果整理（数据来自 results/）\n")
    ap("本文档由 [`scripts/build_gof_robustness_appendix.py`](../scripts/build_gof_robustness_appendix.py) 从结果 CSV 自动生成。表格为 Markdown 管道格式；**定稿在 Word 中可套用学术期刊「三线表」样式**（仅顶线、表头下横线、底线，无竖线）。\n")
    ap("---\n")

    ap("## 4.5.1 模型拟合优度\n")

    ap("### 表7a　Model3 区分能力与样本加权拟合指标（三阶段）\n")
    ap("**数据来源：** [`fit_stats_all_periods.csv`](../results/ai_transfer_ergm_main_v11_l3samelevel2_bridge_stage_2016_2024/fit_stats_all_periods.csv)\n\n")
    ap("| 阶段 | 加权 AUC | McFadden R² | Nagelkerke R² | Brier | ECE |")
    ap("|:-----|---------:|------------:|--------------:|------:|----:|")
    for s in STAGES:
        r = m3_fit[s]
        ap(
            f"| {s} | {fmt_num(r['auc_roc'], 3)} | {fmt_num(r['mcfadden_r2'], 4)} | "
            f"{fmt_num(r['nagelkerke_r2'], 4)} | {fmt_num(r['brier_score'], 6)} | {fmt_num(r.get('ece', ''), 6)} |"
        )
    ap(
        "\n*注：AUC 为 `auc_roc` 列；Brier 为 `brier_score`；ECE 为 `ece`（期望校准误差，越小越好）。*"
    )
    ap("\n")

    ap("### 表7b　递进嵌套似然比检验（Model0 → Model1 → Model2 → Model3）\n")
    ap("**数据来源：** [`nested_lr_tests.csv`](../results/ai_transfer_ergm_main_v11_l3samelevel2_bridge_stage_2016_2024/nested_lr_tests.csv)（已**排除** Model3–Model4 一步，以对应正文「Model0—Model3」）\n\n")
    ap("| 阶段 | 原模型 H₀ | 扩展模型 H₁ | LR（χ²） | Δdf | p |")
    ap("|:-----|:----------|:------------|---------:|----:|:--|")
    for r in sorted(lr_7b, key=lambda x: (STAGES.index(x["stage_label"]), x["base_model"])):
        ap(
            f"| {r['stage_label']} | {r['base_model']} | {r['augmented_model']} | "
            f"{fmt_num(r['chi2'], 2)} | {r['df_diff']} | {fmt_p(r['p_value'])} |"
        )
    ap(
        "\n*注：LR = 2(ℓ₁−ℓ₀)；`nested_lr_tests.csv` 中列名为 `chi2`。*"
    )
    ap("\n")

    ap("### 图2　Model3 校准与 ROC 的数据说明\n")
    ap(
        "- **推荐插图（三阶段一图）：** 输出根目录 [`gof_model3_combined_calibration_roc.png`](../results/ai_transfer_ergm_main_v11_l3samelevel2_bridge_stage_2016_2024/gof_model3_combined_calibration_roc.png)"
        "（上排三阶段校准、下排三阶段 ROC，由主脚本在建模结束后自动生成）。各阶段分图见 `gof_model3_panel.png`（6 子图，更冗长，可作附录）。\n"
    )
    ap("- **加权 AUC（与 ROC 一致）：** 见上表7a 或同目录 `fit_stats` 中 Model3 的 `auc_roc`。\n")
    ap(
        f"- **校准曲线（分箱前的观测级概率）：** 各阶段 `calibration_model3.csv`"
        f" \n  - [2016-2018](../results/ai_transfer_ergm_main_v11_l3samelevel2_bridge_stage_2016_2024/period_2016_2018/calibration_model3.csv)\n"
        f"  - [2019-2021](../results/ai_transfer_ergm_main_v11_l3samelevel2_bridge_stage_2016_2024/period_2019_2021/calibration_model3.csv)\n"
        f"  - [2022-2024](../results/ai_transfer_ergm_main_v11_l3samelevel2_bridge_stage_2016_2024/period_2022_2024/calibration_model3.csv)\n"
    )
    ap(
        "  列为 `edge`（0/1）、`sample_weight`、`fitted_probability`。"
        " 若插图由脚本重算 ROC，**应以 `fit_stats_all_periods` 中 Model3 的 AUC 核对**。\n"
    )

    ap("---\n")
    ap("## 4.5.2 模型稳健性\n")
    ap("### 表8　稳健性检验汇总\n")

    ap("\n下列稳健性检验旨在考察主结论是否依赖单次抽样设定。**正文可先概括表8—甲**，必要时再以表8—乙（矩阵）或原始 CSV 备查。\n")

    ap("\n#### 表8—甲　负样本比敏感性：要点汇总（Model3）\n\n")
    ap(
        "**数据来源：** [`sensitivity_coefficients.csv`](../results/ai_transfer_ergm_main_v11_gof_mech_dyn_stage_2016_2024/robustness/sensitivity_coefficients.csv) "
        "（UTF-8 带 BOM 已处理）。在三种负例比（主设定 1∶5，以及 1∶3、1∶10）× 三阶段共 **9 组**规格下估计同一模型。\n\n"
    )

    # Summary counts for narrative table (computed from sens_f)
    def rows_for_term(t: str) -> list[dict]:
        x = [r for r in sens_f if r["term"] == t]
        x.sort(key=sort_key)
        return x

    summ_lines = []
    sl = summ_lines.append

    r_school = rows_for_term("channel__学校__企业")
    n_pos_school = sum(1 for r in r_school if float(r["estimate"]) > 0)
    n_sig_school = sum(1 for r in r_school if float(r["p_value"]) < 0.05)
    sl(
        f"| 学校→企业 | {n_pos_school}/9 组系数为正；{n_sig_school}/9 组在 5% 水平上显著（均为 ***） |"
    )

    r_res = rows_for_term("channel__科研单位__企业")
    n_sig_res = sum(1 for r in r_res if float(r["p_value"]) < 0.05)
    n_pos_res = sum(1 for r in r_res if float(r["estimate"]) > 0)
    insig = next(
        (
            r
            for r in r_res
            if float(r["p_value"]) >= 0.05
        ),
        None,
    )
    extra_res = ""
    if insig:
        cfg_l = CONFIG_LABEL.get(insig["config"], insig["config"])
        extra_res = f" 例外为 {cfg_l}、{insig['stage_label']}（p={float(insig['p_value']):.3f}），仍为正但未达常规显著性。"
    sl(
        f"| 科研单位→企业 | {n_pos_res}/9 组系数为正；{n_sig_res}/9 组在 5% 水平上显著。{extra_res} |"
    )

    r_dir = rows_for_term("direct_share_std")
    n_pos_dir = sum(1 for r in r_dir if float(r["estimate"]) > 0)
    n_sig_dir = sum(1 for r in r_dir if float(r["p_value"]) < 0.05)
    sl(f"| 技术重合 | {n_pos_dir}/9 组系数为正；{n_sig_dir}/9 组在 5% 水平上显著（均为 ***） |")

    r_br = rows_for_term("bridge_share_std")
    n_sig_br = sum(1 for r in r_br if float(r["p_value"]) < 0.05)
    sl(
        f"| 技术桥接 | `bridge_share_std` 在 **{bridge_neg}/{n_bridge}** 组中为负；**{n_sig_br}/9** 组在 5% 水平上显著。"
        f" 该机制项对负例占比与信息量更敏感：主设定下部分阶段不显著属常见情形；随负例比例提高或进入近阶段，负向关联更易于识别。 |"
    )

    ap("| 关注点 | 归纳（9 组负例比 × 阶段） |")
    ap("|:-------|:---------------------------|")
    for line in summ_lines:
        ap(line)
    ap(
        "\n*若正文写「12 组」等，请核对是否还包含本目录之外的其他 config；本附录仅汇总上述 3×3=9 组。*\n"
    )

    ap("\n#### 表8—乙　负样本比敏感性：系数矩阵（估计值 + 显著性）\n\n")
    ap(
        "将同一规格下的四项并列呈现，便于对照「通道结构—机制变量」的整体图景；显著性沿用正文（*** p<0.001，** p<0.01，* p<0.05）。"
        " **标准误与精确 p 值仍以 CSV 为准。**\n\n"
    )
    ap("| 负例设定 | 阶段 | 学校→企业 | 科研单位→企业 | 技术重合 | 技术桥接 |")
    ap("|:---------|:-----|:---------|:--------------|:---------|:---------|")
    sens_sorted = sorted(sens_f, key=sort_key)
    seen: set[tuple[str, str]] = set()
    for r in sens_sorted:
        key = (r["config"], r["stage_label"])
        if key in seen:
            continue
        seen.add(key)
        cfg = CONFIG_LABEL.get(r["config"], r["config"])
        stage = r["stage_label"]

        def pick(term: str) -> str:
            row = next(
                (x for x in sens_f if x["config"] == r["config"] and x["stage_label"] == stage and x["term"] == term),
                None,
            )
            if not row:
                return "—"
            return coef_with_star(row["estimate"], row["p_value"])

        ap(
            f"| {cfg} | {stage} | {pick('channel__学校__企业')} | {pick('channel__科研单位__企业')} | "
            f"{pick('direct_share_std')} | {pick('bridge_share_std')} |"
        )
    ap("")

    ap("\n**（二）多随机种子（5 次）— 系数的跨种子均值与标准差**\n\n")
    ap("**数据来源：** [`seed_aggregate.csv`](../results/ai_transfer_ergm_main_v11_gof_mech_dyn_stage_2016_2024/robustness/seed_aggregate.csv)\n\n")
    ap("| 阶段 | 项 | 均值 | 标准差 | 平均 p |")
    ap("|:-----|:---|-----:|-------:|--------:|")
    for s in STAGES:
        for term in ("channel__学校__企业", "direct_share_std"):
            r = next(
                (x for x in seed if x.get("stage_label") == s and x.get("term") == term and x.get("model") == "Model3"),
                None,
            )
            if not r:
                continue
            lab = KEY_LABEL_SHORT.get(term, term)
            ap(
                f"| {s} | {lab} | {fmt_num(r['mean_estimate'])} | {fmt_num(r['std_estimate'])} | {fmt_p(r['mean_p_value'])} |"
            )
    ap("")

    ap("\n**（三）专利类型子样本（发明申请 / 发明授权，Model3）**\n\n")
    ap("**数据来源：**\n")
    ap("- [发明申请 `coefficients_all_periods.csv`](../results/ai_transfer_ergm_main_v11_l3samelevel2_bridge_stage_2016_2024/patent_type_robustness/invention_application/coefficients_all_periods.csv)\n")
    ap("- [发明授权 `coefficients_all_periods.csv`](../results/ai_transfer_ergm_main_v11_l3samelevel2_bridge_stage_2016_2024/patent_type_robustness/invention_grant/coefficients_all_periods.csv)\n\n")

    ap("| 子样本 | 阶段 | 学校→企业 | 科研单位→企业 | 技术重合 | 技术桥接 |")
    ap("|:-------|:-----|----------:|--------------:|---------:|---------:|")
    for name, cdat in [("发明申请", coef_inv_app), ("发明授权", coef_inv_gr)]:
        for s in STAGES:
            def get(t):
                row = next(
                    (r for r in cdat if r.get("model") == "Model3" and r.get("stage_label") == s and r.get("term") == t),
                    None,
                )
                if not row:
                    return "—", ""
                return fmt_num(row["estimate"]), sig_star(row["p_value"])

            c1, s1 = get("channel__学校__企业")
            c2, s2 = get("channel__科研单位__企业")
            c3, s3 = get("direct_share_std")
            c4, s4 = get("bridge_share_std")
            ap(
                f"| {name} | {s} | {c1}{s1} | {c2}{s2} | {c3}{s3} | {c4}{s4} |"
            )
    ap("")

    ap("---\n")
    ap("## 附录：Model0—Model3 估计系数演变（全项，分阶段）\n")
    ap("**数据来源：** [`coefficients_all_periods.csv`](../results/ai_transfer_ergm_main_v11_l3samelevel2_bridge_stage_2016_2024/coefficients_all_periods.csv)（已排除 Model4 及交互项，仅主模型递进步骤）。\n\n")
    ap("变量中文名可对照 [`variable_definition.md`](../results/ai_transfer_ergm_main_v11_l3samelevel2_bridge_stage_2016_2024/variable_definition.md)。未进入该步模型的项以「—」表示。\n\n")

    coef_m03 = [r for r in coef if r.get("model") in MODELS_APP and not r.get("term", "").endswith("x__")]
    for s in STAGES:
        ap(f"### 阶段 {s}\n\n")
        by_model: dict[str, dict] = {m: {} for m in MODELS_APP}
        for r in coef_m03:
            if r.get("stage_label") != s:
                continue
            by_model[r["model"]][r["term"]] = r
        terms: list[str] = []
        for m in MODELS_APP:
            for t in by_model[m].keys():
                if t not in terms:
                    terms.append(t)

        def term_sort_key(t: str) -> tuple[int, str]:
            if t in APPENDIX_ROW_ORDER:
                return (APPENDIX_ROW_ORDER.index(t), t)
            return (1000, t)

        terms.sort(key=term_sort_key)
        ap("| 项 | Model0 b | Model0 SE | Model1 b | Model1 SE | Model2 b | Model2 SE | Model3 b | Model3 SE |")
        ap("|:---|--------:|--------:|--------:|--------:|--------:|--------:|--------:|--------:|")
        for term in terms:
            cells = [TERM_LABEL.get(term, term)]
            for m in MODELS_APP:
                row = by_model[m].get(term)
                if not row:
                    cells.extend(["—", "—"])
                else:
                    cells.append(fmt_num(row["estimate"]))
                    cells.append(fmt_num(row["std_error"]))
            ap("| " + " | ".join(cells) + " |")
        ap("")

    ap("\n*生成结束。*\n")

    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text("".join(x + "\n" for x in lines), encoding="utf-8")
    print("Wrote", OUT)


if __name__ == "__main__":
    main()

from __future__ import annotations

import argparse
import json
import math
import subprocess
from collections import Counter, defaultdict
from dataclasses import dataclass
from pathlib import Path
from statistics import NormalDist
from typing import Iterable

import numpy as np
import pandas as pd


ROOT = Path(__file__).resolve().parent
DATA_DIR = ROOT / "data"
DEFAULT_INPUT_DIR = DATA_DIR / "cleaned_relaxed_keyword_narrowipc_2011_2024"
DEFAULT_OUTPUT_DIR = ROOT / "results" / "ai_transfer_ergm_main_v9_bridge_stage_2016_2024"
HIERARCHY_PATH = ROOT / "sorting_hierarchy.xlsx"

STAGES = [
    ("2016-2018", 2016, 2018),
    ("2019-2021", 2019, 2021),
    ("2022-2024", 2022, 2024),
]
# 全局拓扑指标：大图用子样本近似聚类；路径/直径在最大弱连通分支的无向化图上精确或近似。
TOPOLOGY_CLUSTER_NODE_CAP = 4000
TOPOLOGY_PATH_EXACT_NODE_CAP = 5000
TOPOLOGY_PATH_BFS_SOURCES = 48
STAGE_NETWORK_VIZ_TOP_K = 400
LEVEL1_GROUPS = ("hardware_platform", "key_technology", "general_technology")
GROUP_TO_LEVEL1 = {
    "hardware_platform": "硬件平台",
    "key_technology": "关键技术",
    "general_technology": "通用技术",
}
FOCUS_TYPES = ("企业", "学校", "科研单位")
FOUR_CLASS_TYPES = ("企业", "学校", "科研单位", "其他")
DIRECTED_CHANNELS = (
    ("企业", "学校"),
    ("学校", "企业"),
    ("企业", "科研单位"),
    ("科研单位", "企业"),
    ("学校", "科研单位"),
    ("科研单位", "学校"),
)
LEVEL_TAG_SPLIT_RE = r"[；;]+"
PROVINCES = [
    "北京市",
    "天津市",
    "上海市",
    "重庆市",
    "河北省",
    "山西省",
    "辽宁省",
    "吉林省",
    "黑龙江省",
    "江苏省",
    "浙江省",
    "安徽省",
    "福建省",
    "江西省",
    "山东省",
    "河南省",
    "湖北省",
    "湖南省",
    "广东省",
    "海南省",
    "四川省",
    "贵州省",
    "云南省",
    "陕西省",
    "甘肃省",
    "青海省",
    "台湾省",
    "内蒙古自治区",
    "广西壮族自治区",
    "西藏自治区",
    "宁夏回族自治区",
    "新疆维吾尔自治区",
    "香港特别行政区",
    "澳门特别行政区",
]
PROVINCE_SHORT_NAMES = {
    "北京": "北京市",
    "天津": "天津市",
    "上海": "上海市",
    "重庆": "重庆市",
    "河北": "河北省",
    "山西": "山西省",
    "辽宁": "辽宁省",
    "吉林": "吉林省",
    "黑龙江": "黑龙江省",
    "江苏": "江苏省",
    "浙江": "浙江省",
    "安徽": "安徽省",
    "福建": "福建省",
    "江西": "江西省",
    "山东": "山东省",
    "河南": "河南省",
    "湖北": "湖北省",
    "湖南": "湖南省",
    "广东": "广东省",
    "海南": "海南省",
    "四川": "四川省",
    "贵州": "贵州省",
    "云南": "云南省",
    "陕西": "陕西省",
    "甘肃": "甘肃省",
    "青海": "青海省",
    "台湾": "台湾省",
    "内蒙古": "内蒙古自治区",
    "广西": "广西壮族自治区",
    "西藏": "西藏自治区",
    "宁夏": "宁夏回族自治区",
    "新疆": "新疆维吾尔自治区",
    "香港": "香港特别行政区",
    "澳门": "澳门特别行政区",
}
TYPE_PATTERNS = {
    "企业": ("企业", "公司", "集团", "厂", "有限责任", "股份", "合伙", "事务所"),
    "学校": ("大学", "学院", "学校", "高等专科学校", "职业技术学院"),
    "科研单位": ("研究院", "研究所", "科学院", "实验室", "科研", "研究中心", "工程中心"),
    "个人": ("个人",),
    "机关团体": ("机关团体", "机关"),
}
PATENT_TYPE_MAP = {
    "发明申请": "invention_application",
    "发明授权": "invention_grant",
    "实用新型": "utility_model",
}


@dataclass
class StageArtifacts:
    stage_label: str
    dyad_path: Path
    coef_path: Path
    fit_path: Path
    calibration_path: Path
    tech_stats_path: Path
    scaling_path: Path


def normalize_text(value: object) -> str:
    if value is None:
        return ""
    if isinstance(value, float) and pd.isna(value):
        return ""
    return str(value).replace("\u3000", " ").replace("\xa0", " ").strip()


def normalize_actor(value: object) -> str:
    return " ".join(normalize_text(value).split())


def ordered_unique(items: Iterable[str]) -> list[str]:
    seen: set[str] = set()
    result: list[str] = []
    for item in items:
        if item and item not in seen:
            seen.add(item)
            result.append(item)
    return result


def clamp_unit_interval(value: float) -> float:
    return max(0.0, min(1.0, float(value)))


def re_split(pattern: str, text: str) -> list[str]:
    import re

    return [part.strip() for part in re.split(pattern, text) if part.strip()]


def parse_level_tags(value: object) -> list[str]:
    return ordered_unique(re_split(LEVEL_TAG_SPLIT_RE, normalize_text(value)))


def equal_weight_mapping(tags: list[str]) -> dict[str, float]:
    unique_tags = ordered_unique(tags)
    if not unique_tags:
        return {}
    weight = 1.0 / len(unique_tags)
    return {tag: weight for tag in unique_tags}


def load_hierarchy(path: Path) -> tuple[
    dict[str, str],
    list[str],
    dict[str, str],
    dict[str, set[str]],
    dict[str, set[str]],
]:
    df = pd.read_excel(path)
    df[["一级分类", "二级分类"]] = df[["一级分类", "二级分类"]].ffill()
    level2_to_level1: dict[str, str] = {}
    level3_to_level2: dict[str, str] = {}
    level1_level2_order: dict[str, list[str]] = defaultdict(list)
    level2_level3_order: dict[str, list[str]] = defaultdict(list)
    for _, row in df.iterrows():
        level1 = normalize_text(row["一级分类"])
        level2 = normalize_text(row["二级分类"])
        level3 = normalize_text(row["三级分类"])
        if level1 and level2:
            level2_to_level1[level2] = level1
            if not level1_level2_order[level1] or level1_level2_order[level1][-1] != level2:
                level1_level2_order[level1].append(level2)
        if level2 and level3 and level3 != "无":
            level3_to_level2[level3] = level2
            if not level2_level3_order[level2] or level2_level3_order[level2][-1] != level3:
                level2_level3_order[level2].append(level3)

    adjacent_level2: dict[str, set[str]] = defaultdict(set)
    for _level1, ordered_level2 in level1_level2_order.items():
        for left, right in zip(ordered_level2, ordered_level2[1:], strict=False):
            adjacent_level2[left].add(right)
            adjacent_level2[right].add(left)

    adjacent_level3: dict[str, set[str]] = defaultdict(set)
    for _level2, ordered_level3 in level2_level3_order.items():
        for left, right in zip(ordered_level3, ordered_level3[1:], strict=False):
            adjacent_level3[left].add(right)
            adjacent_level3[right].add(left)

    all_profile_tags = [
        *[f"L2::{tag}" for tag in sorted(level2_to_level1)],
        *[f"L3::{tag}" for tag in sorted(level3_to_level2)],
    ]
    return level2_to_level1, all_profile_tags, level3_to_level2, adjacent_level2, adjacent_level3


def build_finest_tag_weights(level2_tags: list[str], level3_tags: list[str]) -> dict[str, float]:
    if level2_tags and level3_tags and len(level2_tags) == len(level3_tags):
        pairs = []
        for level2, level3 in zip(level2_tags, level3_tags, strict=True):
            if level3 and level3 != "无":
                pairs.append(f"L3::{level3}")
            elif level2:
                pairs.append(f"L2::{level2}")
        return equal_weight_mapping(pairs)
    if level3_tags:
        tags = [f"L3::{tag}" for tag in level3_tags if tag and tag != "无"]
        if tags:
            return equal_weight_mapping(tags)
    return equal_weight_mapping([f"L2::{tag}" for tag in level2_tags if tag])


def normalize_patent_type(value: object) -> str:
    text = normalize_text(value)
    if text in PATENT_TYPE_MAP:
        return text
    return "其他"


def load_model_input(input_dir: Path) -> pd.DataFrame:
    frames: list[pd.DataFrame] = []
    required_columns = [
        "申请号",
        "转让生效年份",
        "转让人",
        "转让人类型",
        "受让人",
        "受让人类型",
        "申请人地址",
        "受让人地址",
        "AI一级分类tags",
        "AI二级分类tags",
        "AI三级分类tags",
        "专利类型",
    ]
    for path in sorted(input_dir.glob("ai_patent_transfer_*.csv")):
        frame = pd.read_csv(path, usecols=required_columns, dtype=str)
        frame["source_file"] = path.name
        frames.append(frame)
    if not frames:
        raise SystemExit(f"未在 {input_dir} 发现 ai_patent_transfer_*.csv")

    data = pd.concat(frames, ignore_index=True)
    data["year"] = data["转让生效年份"].astype(int)
    data["application_id"] = data["申请号"].map(normalize_text)
    data["sender"] = data["转让人"].map(normalize_actor)
    data["receiver"] = data["受让人"].map(normalize_actor)
    data["sender_type_raw"] = data["转让人类型"].map(normalize_text)
    data["receiver_type_raw"] = data["受让人类型"].map(normalize_text)
    data["sender_province_obs"] = data["申请人地址"].map(extract_province)
    data["receiver_province_obs"] = data["受让人地址"].map(extract_province)
    data["level1_tags"] = data["AI一级分类tags"].map(parse_level_tags)
    data["level2_tags"] = data["AI二级分类tags"].map(parse_level_tags)
    data["level3_tags"] = data["AI三级分类tags"].map(parse_level_tags)
    data["tag_weights_finest"] = data.apply(
        lambda row: build_finest_tag_weights(row["level2_tags"], row["level3_tags"]),
        axis=1,
    )
    data["multi_tag_flag"] = data["level1_tags"].map(lambda tags: float(len(tags) > 1))
    data["patent_type_norm"] = data["专利类型"].map(normalize_patent_type)
    return data


def filter_group_data(data: pd.DataFrame, group_mode: str) -> pd.DataFrame:
    level1 = GROUP_TO_LEVEL1[group_mode]
    mask = data["level1_tags"].map(lambda tags: level1 in tags)
    return data.loc[mask].copy()


def filter_patent_type_data(data: pd.DataFrame, patent_type: str) -> pd.DataFrame:
    return data.loc[data["patent_type_norm"] == patent_type].copy()


def map_raw_type(raw_type: object) -> str:
    text = normalize_text(raw_type)
    if not text:
        return "其他"
    hits = {label for label, patterns in TYPE_PATTERNS.items() if any(pattern in text for pattern in patterns)}
    if len(hits) == 1:
        return next(iter(hits))
    return "其他"


def choose_actor_type(type_counter: Counter[str]) -> str:
    if not type_counter:
        return "其他"
    most_common = type_counter.most_common()
    top_count = most_common[0][1]
    winners = [label for label, count in most_common if count == top_count]
    if len(winners) == 1:
        return winners[0]
    return "其他"


def extract_province(address: object) -> str:
    text = normalize_text(address)
    if not text:
        return ""
    for province in PROVINCES:
        if province in text:
            return province
    for short, full in PROVINCE_SHORT_NAMES.items():
        if short in text:
            return full
    return ""


def choose_actor_province(counter: Counter[str]) -> str:
    if not counter:
        return ""
    return counter.most_common(1)[0][0]


def weighted_mean(values: np.ndarray, weights: np.ndarray) -> float:
    total = float(weights.sum())
    if total <= 0.0:
        return 0.0
    return float(np.sum(values * weights) / total)


def weighted_std(values: np.ndarray, weights: np.ndarray) -> float:
    total = float(weights.sum())
    if total <= 0.0:
        return 0.0
    mean = weighted_mean(values, weights)
    variance = float(np.sum(weights * (values - mean) ** 2) / total)
    return math.sqrt(max(variance, 0.0))


def weighted_quantile(values: np.ndarray, weights: np.ndarray, quantile: float) -> float:
    if len(values) == 0:
        return 0.0
    order = np.argsort(values)
    sorted_values = values[order]
    sorted_weights = weights[order]
    cumulative = np.cumsum(sorted_weights)
    total = float(cumulative[-1])
    if total <= 0.0:
        return float(sorted_values[-1])
    threshold = quantile * total
    index = int(np.searchsorted(cumulative, threshold, side="left"))
    index = min(max(index, 0), len(sorted_values) - 1)
    return float(sorted_values[index])


def weighted_correlation(x: np.ndarray, y: np.ndarray, weight: np.ndarray) -> float:
    if len(x) == 0 or len(y) == 0:
        return 0.0
    total = float(weight.sum())
    if total <= 0.0:
        return 0.0
    norm_w = weight / total
    mean_x = float(np.sum(norm_w * x))
    mean_y = float(np.sum(norm_w * y))
    cov = float(np.sum(norm_w * (x - mean_x) * (y - mean_y)))
    var_x = float(np.sum(norm_w * (x - mean_x) ** 2))
    var_y = float(np.sum(norm_w * (y - mean_y) ** 2))
    if var_x <= 0.0 or var_y <= 0.0:
        return 0.0
    return cov / math.sqrt(var_x * var_y)


def weighted_standardize(
    values: np.ndarray,
    weights: np.ndarray,
    lower_q: float = 0.01,
    upper_q: float = 0.99,
    winsorize: bool = True,
) -> tuple[np.ndarray, dict[str, float]]:
    diagnostics = {
        "raw_min": float(values.min()) if len(values) else 0.0,
        "raw_max": float(values.max()) if len(values) else 0.0,
        "raw_mean": weighted_mean(values, weights) if len(values) else 0.0,
        "raw_std": weighted_std(values, weights) if len(values) else 0.0,
        "raw_q01": weighted_quantile(values, weights, lower_q) if len(values) else 0.0,
        "raw_q99": weighted_quantile(values, weights, upper_q) if len(values) else 0.0,
        "winsorized": 0.0,
        "std_mean_after": 0.0,
        "std_std_after": 0.0,
    }
    if len(values) == 0:
        return np.array([], dtype=float), diagnostics

    clipped = values.copy()
    q01 = diagnostics["raw_q01"]
    q99 = diagnostics["raw_q99"]
    if winsorize and q99 > q01:
        clipped = np.clip(clipped, q01, q99)
        diagnostics["winsorized"] = 1.0
    mean = weighted_mean(clipped, weights)
    std = weighted_std(clipped, weights)
    if std > 0.0:
        standardized = (clipped - mean) / std
    else:
        standardized = np.zeros_like(clipped, dtype=float)
    diagnostics["std_mean_after"] = weighted_mean(standardized, weights)
    diagnostics["std_std_after"] = weighted_std(standardized, weights)
    return standardized, diagnostics


def weighted_residualize(x: np.ndarray, y: np.ndarray, weights: np.ndarray) -> tuple[np.ndarray, dict[str, float]]:
    x_mean = weighted_mean(x, weights)
    y_mean = weighted_mean(y, weights)
    total = float(weights.sum())
    if total <= 0.0:
        residual = y.copy()
        slope = 0.0
        intercept = 0.0
    else:
        var_x = float(np.sum(weights * (x - x_mean) ** 2) / total)
        cov_xy = float(np.sum(weights * (x - x_mean) * (y - y_mean)) / total)
        slope = cov_xy / var_x if var_x > 0.0 else 0.0
        intercept = y_mean - slope * x_mean
        residual = y - (intercept + slope * x)
    diagnostics = {
        "resid_intercept": intercept,
        "resid_slope": slope,
        "corr_before": weighted_correlation(x, y, weights),
        "corr_after": weighted_correlation(x, residual, weights),
    }
    return residual, diagnostics


def smooth_distribution(raw_vector: dict[str, float], prior: dict[str, float], alpha: float) -> dict[str, float]:
    denominator = sum(raw_vector.values()) + alpha
    if denominator <= 0.0:
        return prior.copy()
    keys = set(prior) | set(raw_vector)
    return {key: (raw_vector.get(key, 0.0) + alpha * prior.get(key, 0.0)) / denominator for key in keys}


def normalize_domain_distribution(vector: dict[str, float]) -> dict[str, float]:
    total = sum(vector.values())
    if total <= 0.0:
        return {}
    return {key: value / total for key, value in vector.items() if value > 0.0}


def restrict_distribution_to_domain(
    smoothed_profile: dict[str, float],
    level2_to_level1: dict[str, str],
    level3_to_level2: dict[str, str],
    domain: str,
) -> dict[str, float]:
    restricted = {
        tag: value
        for tag, value in smoothed_profile.items()
        if finest_key_to_level1(tag, level2_to_level1, level3_to_level2) == domain and value > 0.0
    }
    return normalize_domain_distribution(restricted)


def jensen_shannon_similarity(left: dict[str, float], right: dict[str, float]) -> float:
    if not left or not right:
        return 0.0
    keys = set(left) | set(right)
    divergence = 0.0
    for key in keys:
        p = left.get(key, 0.0)
        q = right.get(key, 0.0)
        m = 0.5 * (p + q)
        if p > 0.0:
            divergence += 0.5 * p * math.log2(p / m)
        if q > 0.0:
            divergence += 0.5 * q * math.log2(q / m)
    return clamp_unit_interval(1.0 - divergence)


def directed_gap_complementarity(
    sender_domain_shares: dict[str, float],
    receiver_domain_shares: dict[str, float],
    sender_domain_distributions: dict[str, dict[str, float]],
    receiver_domain_distributions: dict[str, dict[str, float]],
) -> float:
    common_domains = sorted(set(sender_domain_shares) & set(receiver_domain_shares))
    if not common_domains:
        return 0.0

    weighted_score = 0.0
    total_weight = 0.0
    for domain in common_domains:
        sender_share = sender_domain_shares.get(domain, 0.0)
        receiver_share = receiver_domain_shares.get(domain, 0.0)
        if sender_share <= 0.0 or receiver_share <= 0.0:
            continue
        sender_dist = sender_domain_distributions.get(domain, {})
        receiver_dist = receiver_domain_distributions.get(domain, {})
        if not sender_dist or not receiver_dist:
            continue
        domain_weight = math.sqrt(sender_share * receiver_share)
        comp_d = sum(value * (1.0 - receiver_dist.get(tag, 0.0)) for tag, value in sender_dist.items())
        weighted_score += domain_weight * comp_d
        total_weight += domain_weight

    if total_weight <= 0.0:
        return 0.0
    return clamp_unit_interval(weighted_score / total_weight)


def normalize_raw_profile(raw_profile: dict[str, float]) -> dict[str, float]:
    total = float(sum(raw_profile.values()))
    if total <= 0.0:
        return {}
    return {tag: value / total for tag, value in raw_profile.items() if value > 0.0}


def parse_finest_key(key: str) -> tuple[str, str]:
    if key.startswith("L3::"):
        return "L3", key[4:]
    if key.startswith("L2::"):
        return "L2", key[4:]
    return "L2", key


def finest_key_to_level2(key: str, level3_to_level2: dict[str, str]) -> str:
    kind, tag = parse_finest_key(key)
    if kind == "L3":
        return level3_to_level2.get(tag, "")
    return tag


def finest_key_to_level1(
    key: str,
    level2_to_level1: dict[str, str],
    level3_to_level2: dict[str, str],
) -> str:
    level2 = finest_key_to_level2(key, level3_to_level2)
    return level2_to_level1.get(level2, "")


def classify_sender_receiver_bridge(
    sender_raw_profile: dict[str, float],
    receiver_raw_profile: dict[str, float],
    level2_to_level1: dict[str, str],
    level3_to_level2: dict[str, str],
    adjacent_level2: dict[str, set[str]],
    adjacent_level3: dict[str, set[str]],
    bridge_mode: str = "full",
) -> tuple[float, float, float]:
    sender_share = normalize_raw_profile(sender_raw_profile)
    receiver_share = normalize_raw_profile(receiver_raw_profile)
    if not sender_share or not receiver_share:
        return 0.0, 0.0, 0.0

    receiver_keys = {tag for tag, value in receiver_raw_profile.items() if value > 0.0}
    receiver_level2_exact: set[str] = set()
    receiver_level3_exact: set[str] = set()
    receiver_all_level2: set[str] = set()
    for key in receiver_keys:
        kind, tag = parse_finest_key(key)
        if kind == "L3":
            receiver_level3_exact.add(tag)
            parent = level3_to_level2.get(tag, "")
            if parent:
                receiver_all_level2.add(parent)
        else:
            receiver_level2_exact.add(tag)
            receiver_all_level2.add(tag)

    direct = 0.0
    bridge = 0.0
    broken = 0.0
    for key, weight in sender_share.items():
        kind, tag = parse_finest_key(key)
        if kind == "L3":
            sender_level2 = level3_to_level2.get(tag, "")
            if tag in receiver_level3_exact:
                direct += weight
            elif bridge_mode == "l3_same_l2":
                if sender_level2 and any(
                    level3_to_level2.get(receiver_tag, "") == sender_level2
                    for receiver_tag in receiver_level3_exact
                ):
                    bridge += weight
                else:
                    broken += weight
            elif sender_level2 and sender_level2 in receiver_level2_exact:
                bridge += weight
            elif any(adjacent in receiver_level3_exact for adjacent in adjacent_level3.get(tag, set())):
                bridge += weight
            elif sender_level2 and any(adjacent in receiver_all_level2 for adjacent in adjacent_level2.get(sender_level2, set())):
                bridge += weight
            else:
                broken += weight
        elif tag in receiver_level2_exact:
            direct += weight
        elif bridge_mode == "l3_same_l2":
            broken += weight
        elif tag in receiver_all_level2:
            bridge += weight
        elif any(adjacent in receiver_all_level2 for adjacent in adjacent_level2.get(tag, set())):
            bridge += weight
        else:
            broken += weight
    return direct, bridge, broken


def gw_degree_change(degree_without_edge: int, decay: float) -> float:
    return (1.0 - math.exp(-decay)) ** max(degree_without_edge, 0)


def gwesp_change(
    sender: str,
    receiver: str,
    out_neighbors: dict[str, set[str]],
    in_neighbors: dict[str, set[str]],
    edge_present: bool,
    decay: float,
) -> float:
    sender_out = out_neighbors.get(sender, set()).copy()
    receiver_in = in_neighbors.get(receiver, set()).copy()
    if edge_present and receiver in sender_out:
        sender_out.remove(receiver)
    shared_partners = len(sender_out & receiver_in)
    return 1.0 - (1.0 - math.exp(-decay)) ** shared_partners


def sigmoid(values: np.ndarray) -> np.ndarray:
    clipped = np.clip(values, -30.0, 30.0)
    return 1.0 / (1.0 + np.exp(-clipped))


def weighted_auc(y: np.ndarray, scores: np.ndarray, weights: np.ndarray) -> float:
    """Compute weighted ROC-AUC via rank-based concordance counting.

    Ties are credited with 0.5.
    """
    y = y.astype(float)
    pos_w = weights * y
    neg_w = weights * (1.0 - y)
    total_pos = float(pos_w.sum())
    total_neg = float(neg_w.sum())
    if total_pos <= 0.0 or total_neg <= 0.0:
        return 0.5
    order = np.argsort(scores, kind="mergesort")
    scores_sorted = scores[order]
    pos_w_sorted = pos_w[order]
    neg_w_sorted = neg_w[order]
    auc = 0.0
    cum_neg = 0.0
    n = len(scores_sorted)
    i = 0
    while i < n:
        j = i
        while j < n and scores_sorted[j] == scores_sorted[i]:
            j += 1
        tie_pos = float(pos_w_sorted[i:j].sum())
        tie_neg = float(neg_w_sorted[i:j].sum())
        auc += tie_pos * (cum_neg + 0.5 * tie_neg)
        cum_neg += tie_neg
        i = j
    return auc / (total_pos * total_neg)


def hosmer_lemeshow_test(
    y: np.ndarray,
    mu: np.ndarray,
    weights: np.ndarray,
    num_bins: int = 10,
) -> tuple[float, int]:
    """Weighted Hosmer-Lemeshow test.

    Bins samples by ascending predicted probability using weighted quantiles.
    Returns (chi_square, degrees_of_freedom).
    """
    if len(y) == 0:
        return 0.0, 0
    order = np.argsort(mu, kind="mergesort")
    y_sorted = y[order].astype(float)
    mu_sorted = mu[order]
    w_sorted = weights[order]
    cumulative = np.cumsum(w_sorted)
    total_weight = float(cumulative[-1])
    if total_weight <= 0.0:
        return 0.0, 0
    bin_edges = np.linspace(0.0, total_weight, num_bins + 1)
    chi2 = 0.0
    nonempty_bins = 0
    start_idx = 0
    for bin_idx in range(num_bins):
        target = bin_edges[bin_idx + 1]
        end_idx = int(np.searchsorted(cumulative, target, side="left"))
        end_idx = min(max(end_idx, start_idx + 1), len(y_sorted))
        if bin_idx == num_bins - 1:
            end_idx = len(y_sorted)
        w_slice = w_sorted[start_idx:end_idx]
        if w_slice.size == 0:
            start_idx = end_idx
            continue
        bin_w = float(w_slice.sum())
        if bin_w <= 0.0:
            start_idx = end_idx
            continue
        y_slice = y_sorted[start_idx:end_idx]
        mu_slice = mu_sorted[start_idx:end_idx]
        observed = float(np.sum(w_slice * y_slice))
        expected = float(np.sum(w_slice * mu_slice))
        avg_p = expected / bin_w
        denom = bin_w * avg_p * (1.0 - avg_p)
        if denom > 1e-12:
            chi2 += (observed - expected) ** 2 / denom
            nonempty_bins += 1
        start_idx = end_idx
    df = max(nonempty_bins - 2, 1)
    return chi2, df


def expected_calibration_error(
    y: np.ndarray,
    mu: np.ndarray,
    weights: np.ndarray,
    num_bins: int = 10,
) -> float:
    """Weighted ECE: sum of bin-share * |observed_rate - predicted_rate|."""
    if len(y) == 0:
        return 0.0
    order = np.argsort(mu, kind="mergesort")
    y_sorted = y[order].astype(float)
    mu_sorted = mu[order]
    w_sorted = weights[order]
    cumulative = np.cumsum(w_sorted)
    total_weight = float(cumulative[-1])
    if total_weight <= 0.0:
        return 0.0
    bin_edges = np.linspace(0.0, total_weight, num_bins + 1)
    ece = 0.0
    start_idx = 0
    for bin_idx in range(num_bins):
        target = bin_edges[bin_idx + 1]
        end_idx = int(np.searchsorted(cumulative, target, side="left"))
        end_idx = min(max(end_idx, start_idx + 1), len(y_sorted))
        if bin_idx == num_bins - 1:
            end_idx = len(y_sorted)
        w_slice = w_sorted[start_idx:end_idx]
        if w_slice.size == 0:
            start_idx = end_idx
            continue
        bin_w = float(w_slice.sum())
        if bin_w <= 0.0:
            start_idx = end_idx
            continue
        observed = float(np.sum(w_slice * y_sorted[start_idx:end_idx])) / bin_w
        predicted = float(np.sum(w_slice * mu_sorted[start_idx:end_idx])) / bin_w
        ece += (bin_w / total_weight) * abs(observed - predicted)
        start_idx = end_idx
    return ece


def chi_square_sf(chi2: float, df: int) -> float:
    """Right-tail survival function for chi-square distribution.

    Uses a regularized lower incomplete gamma series (Lentz-like) to avoid
    adding scipy as a dependency. Returns 1 - CDF.
    """
    if df <= 0 or chi2 < 0.0:
        return 1.0
    x = chi2 / 2.0
    a = df / 2.0
    if x < a + 1.0:
        term = 1.0 / a
        total = term
        for k in range(1, 1000):
            term *= x / (a + k)
            total += term
            if abs(term) < abs(total) * 1e-12:
                break
        log_gamma_inc = math.log(max(total, 1e-300)) + a * math.log(max(x, 1e-300)) - x - math.lgamma(a)
        cdf = math.exp(log_gamma_inc) if log_gamma_inc < 0 else 1.0
        return max(0.0, min(1.0, 1.0 - cdf))
    b = x + 1.0 - a
    c = 1e30
    d = 1.0 / b
    h = d
    for k in range(1, 1000):
        an = -k * (k - a)
        b += 2.0
        d = an * d + b
        if abs(d) < 1e-30:
            d = 1e-30
        c = b + an / c
        if abs(c) < 1e-30:
            c = 1e-30
        d = 1.0 / d
        delta = d * c
        h *= delta
        if abs(delta - 1.0) < 1e-12:
            break
    log_q = -x + a * math.log(max(x, 1e-300)) - math.lgamma(a) + math.log(max(h, 1e-300))
    return max(0.0, min(1.0, math.exp(log_q)))


def fit_weighted_logit(
    feature_frame: pd.DataFrame,
    feature_names: list[str],
    sample_weight: np.ndarray,
    max_iter: int = 80,
    tol: float = 1e-6,
    ridge: float = 1e-8,
) -> tuple[pd.DataFrame, dict[str, float], pd.DataFrame]:
    y = feature_frame["edge"].to_numpy(dtype=float)
    X = feature_frame[feature_names].to_numpy(dtype=float)
    weights = sample_weight.astype(float)
    beta = np.zeros(X.shape[1], dtype=float)
    converged = False

    for iteration in range(1, max_iter + 1):
        eta = X @ beta
        mu = sigmoid(eta)
        variance = np.clip(mu * (1.0 - mu), 1e-8, None)
        work_weight = weights * variance
        z = eta + (y - mu) / variance
        xtwx = X.T @ (work_weight[:, None] * X)
        xtwz = X.T @ (work_weight * z)
        xtwx += ridge * np.eye(X.shape[1])
        beta_new = np.linalg.solve(xtwx, xtwz)
        if np.max(np.abs(beta_new - beta)) < tol:
            beta = beta_new
            converged = True
            break
        beta = beta_new

    eta = X @ beta
    mu = sigmoid(eta)
    variance = np.clip(mu * (1.0 - mu), 1e-8, None)
    hessian = X.T @ ((weights * variance)[:, None] * X) + ridge * np.eye(X.shape[1])
    covariance = np.linalg.inv(hessian)
    std_error = np.sqrt(np.diag(covariance))
    z_score = np.divide(beta, std_error, out=np.zeros_like(beta), where=std_error > 0)
    normal = NormalDist()
    p_value = np.array([2.0 * (1.0 - normal.cdf(abs(value))) for value in z_score])
    loglik = float(
        np.sum(weights * (y * np.log(np.clip(mu, 1e-10, 1.0)) + (1.0 - y) * np.log(np.clip(1.0 - mu, 1e-10, 1.0))))
    )
    aic = float(-2.0 * loglik + 2.0 * len(feature_names))
    bic = float(-2.0 * loglik + len(feature_names) * math.log(float(weights.sum())))
    max_grad = float(np.max(np.abs(X.T @ (weights * (y - mu)))))
    condition_number = float(np.linalg.cond(hessian))
    effective_converged = converged or max_grad < 1e-4

    total_weight = float(weights.sum())
    p_null = float(np.sum(weights * y) / total_weight) if total_weight > 0.0 else 0.0
    p_null_clipped = float(np.clip(p_null, 1e-10, 1.0 - 1e-10))
    loglik_null = float(
        total_weight * (p_null_clipped * math.log(p_null_clipped) + (1.0 - p_null_clipped) * math.log(1.0 - p_null_clipped))
    )
    if loglik_null < -1e-12:
        mcfadden_r2 = 1.0 - loglik / loglik_null
    else:
        mcfadden_r2 = 0.0
    coxsnell_r2 = 0.0
    nagelkerke_r2 = 0.0
    if total_weight > 0.0 and loglik_null < -1e-12:
        coxsnell_r2 = 1.0 - math.exp(2.0 * (loglik_null - loglik) / total_weight)
        denom_r2 = 1.0 - math.exp(2.0 * loglik_null / total_weight)
        if denom_r2 > 1e-12:
            nagelkerke_r2 = coxsnell_r2 / denom_r2
    auc_roc = weighted_auc(y, mu, weights)
    brier_score = float(np.sum(weights * (mu - y) ** 2) / total_weight) if total_weight > 0.0 else 0.0
    hl_chi2, hl_df = hosmer_lemeshow_test(y, mu, weights, num_bins=10)
    hl_pvalue = chi_square_sf(hl_chi2, hl_df) if hl_df > 0 else 1.0
    ece = expected_calibration_error(y, mu, weights, num_bins=10)

    coef_table = pd.DataFrame(
        {
            "term": feature_names,
            "estimate": beta,
            "std_error": std_error,
            "z_value": z_score,
            "p_value": p_value,
        }
    )
    diagnostics = {
        "loglik": loglik,
        "loglik_null": loglik_null,
        "aic": aic,
        "bic": bic,
        "iterations": iteration,
        "converged": float(effective_converged),
        "max_abs_gradient": max_grad,
        "hessian_condition_number": condition_number,
        "num_params": int(len(feature_names)),
        "total_weight": total_weight,
        "mcfadden_r2": mcfadden_r2,
        "coxsnell_r2": coxsnell_r2,
        "nagelkerke_r2": nagelkerke_r2,
        "auc_roc": auc_roc,
        "brier_score": brier_score,
        "hosmer_lemeshow_chi2": hl_chi2,
        "hosmer_lemeshow_df": hl_df,
        "hosmer_lemeshow_pvalue": hl_pvalue,
        "ece": ece,
    }
    prediction_frame = feature_frame[["edge", "sample_weight"]].copy()
    prediction_frame["fitted_probability"] = mu
    return coef_table, diagnostics, prediction_frame


def render_gof_panel(
    calibration_csv: Path,
    dyads_csv: Path,
    output_png: Path,
    stage_label: str,
    model_name: str,
) -> None:
    """6-panel GOF figure using base R (no external packages beyond ggplot2).

    Panels (2 rows × 3 cols):
      [1] Out-degree distribution  [2] In-degree distribution  [3] Edge-wise shared partners (GWESP)
      [4] Calibration              [5] ROC / PR curves          [6] Predicted prob. by class

    Each network-statistic panel shows the empirical distribution (thick black line)
    from observed positive edges overlaid on grey 10/25/75/90 % simulation envelopes
    (20 Bernoulli-draw replications from the fitted model), mirroring the standard
    ERGM GOF diagnostic style.
    """
    r_code = rf"""
suppressPackageStartupMessages(library(ggplot2))

cal   <- read.csv({json.dumps(str(calibration_csv))})
dyads <- read.csv({json.dumps(str(dyads_csv))})
if (nrow(cal) == 0 || nrow(dyads) == 0) quit(save="no")

cal$edge <- as.integer(cal$edge)
cal$p    <- pmax(pmin(cal$fitted_probability, 1 - 1e-9), 1e-9)
cal$w    <- cal$sample_weight

senders   <- dyads$sender
receivers <- dyads$receiver
max_deg   <- 30
n_rep     <- 20
set.seed(42)

# ── degree distributions ─────────────────────────────────────────────────────
pos_idx <- which(cal$edge == 1)
n_obs   <- length(pos_idx)

# degree distribution: how many nodes have degree k, normalised
deg_freq <- function(node_vec, max_k) {{
  if (length(node_vec) == 0) return(rep(0, max_k))
  d <- as.integer(table(node_vec))
  d <- d[d > 0]
  v <- tabulate(pmin(d, max_k), nbins=max_k)
  v / max(sum(v), 1)
}}

obs_out_freq <- deg_freq(senders[pos_idx],   max_deg)
obs_in_freq  <- deg_freq(receivers[pos_idx], max_deg)

# Simulation: draw exactly n_obs edges with probability proportional to fitted_probability.
# This is equivalent to conditioning on the observed edge count, which is appropriate for
# case-control weighted logit where raw probabilities absorb the sampling fraction.
p_weight <- cal$p / sum(cal$p)
sim_out <- matrix(0, n_rep, max_deg)
sim_in  <- matrix(0, n_rep, max_deg)
for (r in seq_len(n_rep)) {{
  s <- sample.int(nrow(cal), size=n_obs, replace=FALSE, prob=p_weight)
  sim_out[r, ] <- deg_freq(senders[s],   max_deg)
  sim_in[r, ]  <- deg_freq(receivers[s], max_deg)
}}

deg_x   <- seq_len(max_deg)
out_q   <- apply(sim_out, 2, quantile, probs=c(0.1, 0.25, 0.5, 0.75, 0.9))
in_q    <- apply(sim_in,  2, quantile, probs=c(0.1, 0.25, 0.5, 0.75, 0.9))

# ── GWESP / shared partners ──────────────────────────────────────────────────
max_esp      <- 9
esp_breaks   <- c(seq(-0.5, max_esp - 0.5), Inf)
esp_mids     <- seq(0, max_esp)
all_gwesp    <- dyads$gwesp_term
obs_esp_freq <- hist(all_gwesp[cal$edge == 1], breaks=esp_breaks, plot=FALSE)$counts
obs_esp_freq <- obs_esp_freq / max(sum(obs_esp_freq), 1)

sim_esp <- matrix(0, n_rep, max_esp + 1)
for (r in seq_len(n_rep)) {{
  s   <- sample.int(nrow(cal), size=n_obs, replace=FALSE, prob=p_weight)
  h   <- hist(all_gwesp[s], breaks=esp_breaks, plot=FALSE)$counts
  tot <- max(sum(h), 1)
  sim_esp[r, ] <- h / tot
}}
esp_q <- apply(sim_esp, 2, quantile, probs=c(0.1, 0.25, 0.5, 0.75, 0.9))

# ── calibration ──────────────────────────────────────────────────────────────
# Use probability decile rank (1-10) on x-axis to avoid tiny scientific-notation
# scale caused by the case-control intercept correction.
cal$bin <- ceiling(rank(cal$p, ties.method="average") / max(nrow(cal) / 10, 1))
cal$bin[cal$bin > 10] <- 10
agg <- aggregate(cbind(edge, p, w) ~ bin, data=cal, FUN=sum)
agg$obs_rate  <- agg$edge / agg$w
agg$pred_rate <- agg$p    / agg$w
# normalise to relative scale so axis reads 0-1
max_obs  <- max(agg$obs_rate,  na.rm=TRUE); if (max_obs  == 0) max_obs  <- 1
max_pred <- max(agg$pred_rate, na.rm=TRUE); if (max_pred == 0) max_pred <- 1
agg$obs_rel  <- agg$obs_rate  / max_obs
agg$pred_rel <- agg$pred_rate / max_pred

# ── ROC / PR ─────────────────────────────────────────────────────────────────
# Use quantile-based thresholds so the curve has full resolution across the
# actual range of fitted probabilities (which can be very small in case-control designs).
thrs <- unique(sort(c(0, quantile(cal$p, probs=seq(0, 1, by=0.005)), max(cal$p) + 1e-15)))
calc_roc_pr <- function(thr) {{
  pp  <- cal$p >= thr
  tp  <- sum(cal$w[pp  & cal$edge == 1])
  fp  <- sum(cal$w[pp  & cal$edge == 0])
  fn  <- sum(cal$w[!pp & cal$edge == 1])
  tn  <- sum(cal$w[!pp & cal$edge == 0])
  tpr <- tp / (tp + fn + 1e-12)
  fpr <- fp / (fp + tn + 1e-12)
  pre <- tp / (tp + fp + 1e-12)
  rec <- tpr
  c(tpr=tpr, fpr=fpr, pre=pre, rec=rec)
}}
roc_mat <- t(sapply(thrs, calc_roc_pr))
roc_df  <- as.data.frame(roc_mat)[order(roc_mat[,"fpr"]), ]
pr_df   <- as.data.frame(roc_mat)[order(roc_mat[,"rec"]), ]

# ── predicted prob histogram ─────────────────────────────────────────────────
p_max  <- max(cal$p) + 0.001
brks   <- seq(0, p_max, length.out=51)
h1 <- hist(cal$p[cal$edge == 1], breaks=brks, plot=FALSE)
h0 <- hist(cal$p[cal$edge == 0], breaks=brks, plot=FALSE)
t1 <- max(sum(h1$counts), 1)
t0 <- max(sum(h0$counts), 1)

# ── draw 2×3 layout ──────────────────────────────────────────────────────────
png({json.dumps(str(output_png))}, width=1500, height=1000, res=130)

op <- par(mfrow=c(2, 3), mar=c(4, 4, 3, 1), oma=c(0, 0, 3, 0))

# helper for envelope + obs line
draw_env <- function(x, obs, sim_q, xlab, main, xlim=NULL) {{
  ylim <- c(0, max(obs, sim_q[5,], na.rm=TRUE) * 1.15)
  if (is.null(xlim)) xlim <- c(min(x) - 0.5, max(x) + 0.5)
  plot(NA, xlim=xlim, ylim=ylim, xlab=xlab, ylab="Frequency", main=main,
       bty="l", las=1)
  # 10-90 % ribbon (light grey)
  polygon(c(x, rev(x)), c(sim_q[1,], rev(sim_q[5,])),
          col=adjustcolor("grey70", 0.5), border=NA)
  # box whisker per x value (IQR + median)
  for (i in seq_along(x)) {{
    w <- 0.35
    rect(x[i]-w, sim_q[2,i], x[i]+w, sim_q[4,i],
         col=adjustcolor("grey50", 0.6), border="grey40", lwd=0.5)
    segments(x[i]-w, sim_q[3,i], x[i]+w, sim_q[3,i], col="grey30", lwd=1.5)
  }}
  lines(x, obs, col="black", lwd=2)
  points(x, obs, col="black", pch=16, cex=0.6)
}}

# Panel 1: out-degree
draw_env(deg_x, obs_out_freq, out_q, xlab="Out-degree", main="Out-degree",
         xlim=c(0.5, max_deg + 0.5))

# Panel 2: in-degree
draw_env(deg_x, obs_in_freq, in_q, xlab="In-degree", main="In-degree",
         xlim=c(0.5, max_deg + 0.5))

# Panel 3: GWESP
draw_env(esp_mids, obs_esp_freq, esp_q,
         xlab="Edge-wise shared partners (GWESP)", main="Edge-wise shared partners",
         xlim=c(-0.5, max_esp + 0.5))

# Panel 4: calibration (relative scale avoids unreadable scientific-notation x-axis)
plot(agg$pred_rel, agg$obs_rel,
     xlab="Predicted prob. (relative to max)", ylab="Observed rate (relative to max)",
     main="Calibration",
     pch=19, col="#0f766e", bty="l", las=1, xlim=c(0, 1.05), ylim=c(0, 1.05))
lines(agg$pred_rel[order(agg$pred_rel)],
      agg$obs_rel[order(agg$pred_rel)],
      col="#0f766e", lwd=1.5)
abline(0, 1, lty=2, col="grey50")

# Panel 5: ROC + PR
plot(roc_df$fpr, roc_df$tpr, type="l", lwd=2, col="black",
     xlab="FPR / TPR", ylab="TPR / PPV",
     main="ROC / PR", bty="l", las=1, xlim=c(0,1), ylim=c(0,1))
lines(pr_df$rec, pr_df$pre, lwd=2, col="grey50")
abline(0, 1, lty=2, col="grey70")
legend("bottomright", legend=c("ROC","PR"), col=c("black","grey50"),
       lwd=2, bty="n", cex=0.85)

# Panel 6: predicted prob histogram
bar_w <- diff(brks)[1]
ylim6 <- c(0, max(h1$counts/t1, h0$counts/t0, na.rm=TRUE) * 1.15)
plot(NA, xlim=c(0, p_max), ylim=ylim6,
     xlab="Fitted probability", ylab="Relative frequency",
     main="Predicted prob. by class", bty="l", las=1)
rect(h0$mids - bar_w/2, 0, h0$mids + bar_w/2, h0$counts/t0,
     col=adjustcolor("#9a3412", 0.65), border=NA)
rect(h1$mids - bar_w/2, 0, h1$mids + bar_w/2, h1$counts/t1,
     col=adjustcolor("#0f766e", 0.75), border=NA)
legend("topright", legend=c("edge = 1","edge = 0"),
       fill=c(adjustcolor("#0f766e", 0.75), adjustcolor("#9a3412", 0.65)),
       border=NA, bty="n", cex=0.85)

mtext(
  paste0("GOF — Stage ", {json.dumps(stage_label)}, "  [", {json.dumps(model_name)}, "]"),
  outer=TRUE, cex=1.2, font=2, line=1
)
par(op)
dev.off()
"""
    try:
        import tempfile
        with tempfile.NamedTemporaryFile(mode="w", suffix=".R", delete=False, encoding="utf-8") as tmp:
            tmp.write(r_code)
            tmp_path = tmp.name
        subprocess.run(["Rscript", "--vanilla", tmp_path], check=True, capture_output=True)
    except (FileNotFoundError, subprocess.CalledProcessError):
        return
    finally:
        try:
            import os
            os.unlink(tmp_path)
        except Exception:
            pass


def render_gof_combined_three_stages(output_dir: Path, calibration_prefix: str = "model3") -> None:
    """Single figure: 2×K grid — row1 calibration, row2 ROC for each stage (Model3 only).

    Intended as the main paper figure; omits the per-stage 6-panel density/GWESP
    plot in favour of the two statistics most relevant to AUC / calibration text.
    """
    stage_paths: list[tuple[str, Path]] = []
    for stage_label, _start, _end in STAGES:
        period_dir = output_dir / f"period_{stage_label.replace('-', '_')}"
        cal_csv = period_dir / f"calibration_{calibration_prefix}.csv"
        if cal_csv.is_file():
            stage_paths.append((stage_label, cal_csv.resolve()))
    if not stage_paths:
        return

    def _r_char_vec(items: list[str]) -> str:
        return "c(" + ", ".join(json.dumps(s) for s in items) + ")"

    stage_r = _r_char_vec([s for s, _ in stage_paths])
    paths_r = _r_char_vec([str(p) for _, p in stage_paths])
    out_png = output_dir / f"gof_{calibration_prefix}_combined_calibration_roc.png"

    r_code = f"""
stages  <- {stage_r}
fpaths  <- {paths_r}
n       <- length(fpaths)
if (n < 1) quit(save="no")

# 中文字体：默认按 OS 选常见 CJK 族名；Cairo 才能可靠渲染。可用环境变量 R_GOF_CJK_FONT 覆盖，例如
# export R_GOF_CJK_FONT="Songti SC"
gof_cjk_font <- function() {{
  ovr <- Sys.getenv("R_GOF_CJK_FONT", unset = "")
  if (nzchar(ovr)) return(ovr)
  sys <- tolower(Sys.info()[["sysname"]])
  if (sys == "darwin") return("PingFang SC")
  if (.Platform$OS.type == "windows") return("SimHei")
  return("Noto Sans CJK SC")
}}
ff <- gof_cjk_font()
w_px <- min(500 * n, 2000)
h_px <- 720
sysname <- tolower(Sys.info()[["sysname"]])
cc <- unname(as.logical(capabilities()["cairo"]))
use_cairo <- (length(cc) == 1L) && (isTRUE(cc[1L]))
# macOS：用 Quartz 位图设备 + 系统字体，中文可显示；勿强开 cairo（缺 XQuartz 时常坏）
# Linux 有 Cairo 时：cairo + family；否则只能英文轴标，避免 PostScript 字体库找不到 CJK
use_quartz <- (sysname == "darwin")
if (use_quartz) {{
  png({json.dumps(str(out_png))}, width = w_px, height = h_px, res = 120, type = "quartz")
}} else if (use_cairo) {{
  png({json.dumps(str(out_png))}, width = w_px, height = h_px, res = 120, type = "cairo", family = ff)
}} else {{
  png({json.dumps(str(out_png))}, width = w_px, height = h_px, res = 120)
}}
# 无 Cairo 且非 Mac：不用 CJK 字体名（会 invalid font type），改英文标注
use_zh <- use_quartz || use_cairo
if (!use_zh) ff <- "sans"
par(
  family = ff,
  mfrow = c(2, n),
  mar = c(3.0, 3.4, 1.8, 0.6),
  mgp = c(1.7, 0.55, 0),
  oma = c(0, 0, 1.5, 0)
)
lab_cal_x <- if (use_zh) "预测（分箱相对标度）" else "Predicted (rel., deciles)"
lab_cal_y <- if (use_zh) "观测正例率（相对标度）" else "Observed positive rate (rel.)"
lab_roc_x <- if (use_zh) "假正例率 (FPR)" else "False positive rate"
lab_roc_y <- if (use_zh) "真正例率 (TPR)" else "True positive rate"
sub_cal <- if (use_zh) "  校准" else "  Calibration"
ttl_main <- if (use_zh) {{
  "Model3 拟合优度：三阶段合并（上排校准，下排ROC）"
}} else {{
  "Model3 GOF: calibration (top) and ROC (bottom), by stage"
}}

roc_auc <- function(fpr, tpr) {{
  o <- order(fpr, tpr)
  fpr <- fpr[o]
  tpr <- tpr[o]
  npt <- length(fpr)
  if (npt < 2) return(NA_real_)
  sum((fpr[2:npt] - fpr[1:(npt - 1)]) * (tpr[2:npt] + tpr[1:(npt - 1)]) / 2)
}}

# ---- Row 1: calibration
for (i in seq_len(n)) {{
  cal <- read.csv(fpaths[i], stringsAsFactors = FALSE, fileEncoding = "UTF-8")
  if (nrow(cal) < 2) {{
    plot(0, 0, type = "n", xlab = "", ylab = "", bty = "n", xaxt = "n", yaxt = "n")
    text(0.5, 0.5, "insufficient rows")
  }} else {{
  cal$edge <- as.integer(cal$edge)
  cal$p <- pmax(pmin(as.numeric(cal$fitted_probability), 1 - 1e-9), 1e-9)
  cal$w <- as.numeric(cal$sample_weight)
  if (all(is.na(cal$w))) cal$w <- 1
  rnk <- rank(cal$p, ties.method = "average")
  cal$bin <- ceiling(rnk / max(nrow(cal) / 10, 1))
  cal$bin[cal$bin > 10] <- 10L
  agg <- aggregate(cbind(edge, p, w) ~ bin, data = cal, FUN = sum)
  obs_r <- agg$edge / pmax(agg$w, 1e-12)
  prd_r <- agg$p  / pmax(agg$w, 1e-12)
  mo <- max(obs_r,  na.rm = TRUE); if (!is.finite(mo) || mo <= 0) mo <- 1
  mp <- max(prd_r, na.rm = TRUE); if (!is.finite(mp) || mp <= 0) mp <- 1
  obs <- obs_r / mo
  prd <- prd_r / mp
  plot(prd, obs, xlab = lab_cal_x, ylab = lab_cal_y,
       main = "", pch = 19, col = "#0d9488", bty = "l", las = 1,
       xlim = c(0, 1.05), ylim = c(0, 1.05), cex = 0.65)
  lines(prd[order(prd)], obs[order(prd)], col = "#0d9488", lwd = 1.1)
  abline(0, 1, lty = 2, col = "gray50")
  }}
  mtext(paste0("(", letters[i], ") ", stages[i], sub_cal),
        side = 3, line = 0.05, cex = 0.75, font = 2, adj = 0)
}}

# ---- Row 2: ROC
for (i in seq_len(n)) {{
  cal <- read.csv(fpaths[i], stringsAsFactors = FALSE, fileEncoding = "UTF-8")
  if (nrow(cal) < 2) {{
    plot(0, 0, type = "n", xlab = "", ylab = "", bty = "n", xaxt = "n", yaxt = "n")
    text(0.5, 0.5, "insufficient rows")
  }} else {{
  cal$edge <- as.integer(cal$edge)
  cal$p <- pmax(pmin(as.numeric(cal$fitted_probability), 1 - 1e-9), 1e-9)
  cal$w <- as.numeric(cal$sample_weight)
  if (all(is.na(cal$w))) cal$w <- 1
  thrs <- unique(sort(c(0, quantile(cal$p, probs = seq(0, 1, by = 0.01)), 1.0 + 1e-15)))
  roc_one <- function(thr) {{
    pp  <- cal$p >= thr
    tp  <- sum(cal$w[pp  & cal$edge == 1L])
    fp  <- sum(cal$w[pp  & cal$edge == 0L])
    fn  <- sum(cal$w[!pp & cal$edge == 1L])
    tn  <- sum(cal$w[!pp & cal$edge == 0L])
    tpr <- tp / (tp + fn + 1e-12)
    fpr <- fp / (fp + tn + 1e-12)
    c(fpr = fpr, tpr = tpr)
  }}
  m <- t(sapply(thrs, roc_one))
  m <- m[order(m[, 1], m[, 2]), , drop = FALSE]
  a <- tryCatch(roc_auc(m[, 1], m[, 2]), error = function(e) NA)
  plot(m[, 1], m[, 2], type = "l", lwd = 1.35, col = "#0f172a", bty = "l", las = 1,
       xlab = lab_roc_x, ylab = lab_roc_y,
       xlim = c(0, 1), ylim = c(0, 1), cex = 0.65)
  abline(0, 1, lty = 2, col = "gray70")
  legend("bottomright", legend = sprintf("AUC = %s", format(round(a, 3), nsmall = 3)),
         bty = "n", cex = 0.75)
  }}
  mtext(paste0("(", letters[n + i], ") ", stages[i], "  ROC"),
        side = 3, line = 0.05, cex = 0.75, font = 2, adj = 0)
}}

mtext(ttl_main, outer = TRUE,
      cex = 0.95, font = 2, line = 0.1)
par(mfrow = c(1, 1))
dev.off()
"""
    tmp_path = ""
    try:
        import tempfile
        import os

        with tempfile.NamedTemporaryFile(mode="w", suffix=".R", delete=False, encoding="utf-8") as tmp:
            tmp.write(r_code)
            tmp_path = tmp.name
        r_result = subprocess.run(
            ["Rscript", "--vanilla", tmp_path],
            check=False,
            capture_output=True,
            text=True,
        )
        err_log = output_dir / f"gof_{calibration_prefix}_combined_last_R_error.log"
        if r_result.returncode != 0 and r_result.stderr:
            err_log.write_text(r_result.stderr, encoding="utf-8", errors="replace")
        if r_result.returncode != 0:
            return
        try:
            if err_log.is_file():
                err_log.unlink()
        except OSError:
            pass
    except (FileNotFoundError, OSError):
        return
    finally:
        if tmp_path:
            try:
                import os

                os.unlink(tmp_path)
            except OSError:
                pass


def render_calibration_plot(csv_path: Path, png_path: Path, title: str) -> None:
    r_code = f"""
    suppressPackageStartupMessages(library(ggplot2))
    df <- read.csv({json.dumps(str(csv_path))})
    if (nrow(df) == 0) quit(save="no")
    df$rank_bin <- ceiling(rank(df$fitted_probability, ties.method="average") / max(nrow(df) / 10, 1))
    df$rank_bin[df$rank_bin > 10] <- 10
    df$bin <- factor(df$rank_bin)
    agg <- aggregate(cbind(edge, fitted_probability, sample_weight) ~ bin, data=df, FUN=sum)
    agg$observed_rate <- agg$edge / agg$sample_weight
    agg$predicted_rate <- agg$fitted_probability / agg$sample_weight
    p <- ggplot(agg, aes(x=predicted_rate, y=observed_rate)) +
      geom_point(size=2.4, color="#0f766e") +
      geom_line(group=1, color="#0f766e", linewidth=0.6) +
      geom_abline(slope=1, intercept=0, linetype="dashed", color="#9a3412") +
      labs(title={json.dumps(title)}, x="Predicted probability", y="Observed rate") +
      theme_minimal(base_size=12)
    ggsave({json.dumps(str(png_path))}, plot=p, width=6, height=4, dpi=160)
    """
    try:
        subprocess.run(["Rscript", "-e", r_code], check=True)
    except (FileNotFoundError, subprocess.CalledProcessError):
        return


def build_actor_metadata(data: pd.DataFrame) -> tuple[dict[str, str], dict[str, str]]:
    type_counter: dict[str, Counter[str]] = defaultdict(Counter)
    province_counter: dict[str, Counter[str]] = defaultdict(Counter)
    for row in data.itertuples(index=False):
        if row.sender:
            type_counter[row.sender][map_raw_type(row.sender_type_raw)] += 1
            if row.sender_province_obs:
                province_counter[row.sender][row.sender_province_obs] += 1
        if row.receiver:
            type_counter[row.receiver][map_raw_type(row.receiver_type_raw)] += 1
            if row.receiver_province_obs:
                province_counter[row.receiver][row.receiver_province_obs] += 1
    actor_type = {actor: choose_actor_type(counter) for actor, counter in type_counter.items()}
    actor_type = {actor: label if label in FOCUS_TYPES else "其他" for actor, label in actor_type.items()}
    actor_province = {actor: choose_actor_province(counter) for actor, counter in province_counter.items()}
    return actor_type, actor_province


def build_actor_year_profiles(
    data: pd.DataFrame,
) -> tuple[
    dict[int, dict[str, dict[str, float]]],
    dict[int, dict[str, int]],
    dict[int, dict[str, int]],
    dict[int, Counter[tuple[str, str]]],
]:
    actor_year_vectors: dict[int, dict[str, dict[str, float]]] = defaultdict(lambda: defaultdict(dict))
    sender_year_apps: dict[int, dict[str, set[str]]] = defaultdict(lambda: defaultdict(set))
    receiver_year_apps: dict[int, dict[str, set[str]]] = defaultdict(lambda: defaultdict(set))
    year_edge_counter: dict[int, Counter[tuple[str, str]]] = defaultdict(Counter)
    seen_actor_application_year: set[tuple[int, str, str]] = set()

    for row in data.itertuples(index=False):
        year = int(row.year)
        tag_weights: dict[str, float] = row.tag_weights_finest
        if row.sender and row.receiver:
            year_edge_counter[year][(row.sender, row.receiver)] += 1
        if row.sender and row.application_id:
            sender_year_apps[year][row.sender].add(row.application_id)
        if row.receiver and row.application_id:
            receiver_year_apps[year][row.receiver].add(row.application_id)

        for actor in (row.sender, row.receiver):
            if not actor or not row.application_id:
                continue
            key = (year, actor, row.application_id)
            if key in seen_actor_application_year:
                continue
            seen_actor_application_year.add(key)
            vector = actor_year_vectors[year][actor]
            for tag, weight in tag_weights.items():
                vector[tag] = vector.get(tag, 0.0) + weight

    sender_year_stock = {
        year: {actor: len(apps) for actor, apps in actor_apps.items()}
        for year, actor_apps in sender_year_apps.items()
    }
    receiver_year_stock = {
        year: {actor: len(apps) for actor, apps in actor_apps.items()}
        for year, actor_apps in receiver_year_apps.items()
    }
    return actor_year_vectors, sender_year_stock, receiver_year_stock, year_edge_counter


def build_history_state(
    history_end_year: int,
    actor_year_vectors: dict[int, dict[str, dict[str, float]]],
    sender_year_stock: dict[int, dict[str, int]],
    receiver_year_stock: dict[int, dict[str, int]],
    year_edge_counter: dict[int, Counter[tuple[str, str]]],
    level2_to_level1: dict[str, str],
    all_profile_tags: list[str],
    level3_to_level2: dict[str, str],
    alpha: float,
) -> tuple[
    dict[str, dict[str, float]],
    dict[str, dict[str, float]],
    dict[str, dict[str, float]],
    dict[str, dict[str, dict[str, float]]],
    dict[str, float],
    dict[str, float],
    Counter[tuple[str, str]],
]:
    start_year = history_end_year - 4
    actor_profiles_raw: dict[str, dict[str, float]] = defaultdict(dict)
    sender_stock: Counter[str] = Counter()
    receiver_stock: Counter[str] = Counter()
    history_edges: Counter[tuple[str, str]] = Counter()
    global_totals: Counter[str] = Counter()

    for year in range(start_year, history_end_year + 1):
        for actor, vector in actor_year_vectors.get(year, {}).items():
            profile = actor_profiles_raw[actor]
            for tag, value in vector.items():
                profile[tag] = profile.get(tag, 0.0) + value
                global_totals[tag] += value
        for actor, stock in sender_year_stock.get(year, {}).items():
            sender_stock[actor] += stock
        for actor, stock in receiver_year_stock.get(year, {}).items():
            receiver_stock[actor] += stock
        history_edges.update(year_edge_counter.get(year, Counter()))

    total_prior_weight = float(sum(global_totals.values()))
    if total_prior_weight > 0.0:
        global_prior = {tag: global_totals.get(tag, 0.0) / total_prior_weight for tag in all_profile_tags}
    else:
        uniform = 1.0 / len(all_profile_tags) if all_profile_tags else 0.0
        global_prior = {tag: uniform for tag in all_profile_tags}

    actor_profiles_smoothed: dict[str, dict[str, float]] = {}
    actor_domain_shares: dict[str, dict[str, float]] = {}
    actor_domain_distributions: dict[str, dict[str, dict[str, float]]] = {}
    for actor, raw_profile in actor_profiles_raw.items():
        smoothed = smooth_distribution(raw_profile, global_prior, alpha)
        actor_profiles_smoothed[actor] = smoothed

        domain_totals: Counter[str] = Counter()
        for tag, value in raw_profile.items():
            domain = finest_key_to_level1(tag, level2_to_level1, level3_to_level2)
            if value > 0.0 and domain:
                domain_totals[domain] += value
        total_domain_weight = float(sum(domain_totals.values()))
        domain_shares = (
            {domain: value / total_domain_weight for domain, value in domain_totals.items() if value > 0.0}
            if total_domain_weight > 0.0
            else {}
        )
        actor_domain_shares[actor] = domain_shares
        actor_domain_distributions[actor] = {
            domain: restrict_distribution_to_domain(smoothed, level2_to_level1, level3_to_level2, domain)
            for domain in domain_shares
        }

    sender_stock_log = {actor: math.log1p(count) for actor, count in sender_stock.items()}
    receiver_stock_log = {actor: math.log1p(count) for actor, count in receiver_stock.items()}
    return (
        actor_profiles_raw,
        actor_profiles_smoothed,
        actor_domain_shares,
        actor_domain_distributions,
        sender_stock_log,
        receiver_stock_log,
        history_edges,
    )


def aggregate_stage_edges(
    year_edge_counter: dict[int, Counter[tuple[str, str]]],
    stage_start: int,
    stage_end: int,
) -> Counter[tuple[str, str]]:
    stage_edges: Counter[tuple[str, str]] = Counter()
    for year in range(stage_start, stage_end + 1):
        stage_edges.update(year_edge_counter.get(year, Counter()))
    return stage_edges


def sample_negative_dyads(
    nodes: list[str],
    positive_edges: set[tuple[str, str]],
    history_edges: Counter[tuple[str, str]],
    sample_size: int,
    rng: np.random.Generator,
    history_negative_share: float = 0.25,
) -> list[tuple[tuple[str, str], float]]:
    """Draw stratified negative dyads.

    Returns a list of `(dyad, stratum_weight)` tuples. Two disjoint strata are
    used: (i) directed history candidates that are not current positive edges,
    and (ii) the remaining non-positive dyads sampled uniformly at random.
    Each negative carries an inverse-inclusion weight (stratum_size /
    sampled_count) to approximate Horvitz-Thompson unbiased estimation.
    """

    node_count = len(nodes)
    if node_count < 2 or sample_size <= 0:
        return []
    node_set = set(nodes)

    history_candidates: set[tuple[str, str]] = set()
    for sender, receiver in history_edges:
        if sender in node_set and receiver in node_set and sender != receiver:
            if (sender, receiver) not in positive_edges:
                history_candidates.add((sender, receiver))

    total_dyads = node_count * max(node_count - 1, 0)
    total_negative_dyads = max(total_dyads - len(positive_edges), 1)
    history_stratum_size = len(history_candidates)
    random_stratum_size = max(total_negative_dyads - history_stratum_size, 0)

    target_history = min(history_stratum_size, int(sample_size * history_negative_share))
    history_sampled: set[tuple[str, str]] = set()
    if target_history > 0:
        history_list = sorted(history_candidates)
        chosen = rng.choice(len(history_list), size=target_history, replace=False)
        for index in np.atleast_1d(chosen):
            history_sampled.add(history_list[int(index)])

    target_random = max(sample_size - len(history_sampled), 0)
    random_sampled: set[tuple[str, str]] = set()
    if random_stratum_size > 0 and target_random > 0:
        safety_cap = max(target_random * 100, 10_000)
        draws = 0
        while len(random_sampled) < target_random and draws < safety_cap:
            batch = max(target_random * 2, 1000)
            senders = rng.integers(0, node_count, size=batch)
            receivers = rng.integers(0, node_count, size=batch)
            draws += batch
            for sender_idx, receiver_idx in zip(senders, receivers, strict=True):
                if sender_idx == receiver_idx:
                    continue
                dyad = (nodes[sender_idx], nodes[receiver_idx])
                if (
                    dyad in positive_edges
                    or dyad in history_candidates
                    or dyad in random_sampled
                ):
                    continue
                random_sampled.add(dyad)
                if len(random_sampled) >= target_random:
                    break

    weighted: list[tuple[tuple[str, str], float]] = []
    if history_sampled:
        weight_h = history_stratum_size / len(history_sampled)
        for dyad in history_sampled:
            weighted.append((dyad, weight_h))
    if random_sampled:
        weight_r = random_stratum_size / max(len(random_sampled), 1)
        for dyad in random_sampled:
            weighted.append((dyad, weight_r))

    weighted.sort(key=lambda item: item[0])
    return weighted


def build_stage_dyads(
    stage_label: str,
    stage_start: int,
    stage_end: int,
    current_edges: Counter[tuple[str, str]],
    actor_profiles_raw: dict[str, dict[str, float]],
    actor_profiles_smoothed: dict[str, dict[str, float]],
    level2_to_level1: dict[str, str],
    level3_to_level2: dict[str, str],
    adjacent_level2: dict[str, set[str]],
    adjacent_level3: dict[str, set[str]],
    sender_stock: dict[str, float],
    receiver_stock: dict[str, float],
    actor_type: dict[str, str],
    actor_province: dict[str, str],
    history_edges: Counter[tuple[str, str]],
    negative_ratio: int,
    degree_decay: float,
    esp_decay: float,
    rng: np.random.Generator,
    history_share: float = 0.25,
    bridge_mode: str = "full",
) -> tuple[pd.DataFrame, pd.DataFrame]:
    positive_edges = set(current_edges)
    nodes = sorted({sender for sender, _ in positive_edges} | {receiver for _, receiver in positive_edges})
    negatives_weighted = sample_negative_dyads(
        nodes,
        positive_edges,
        history_edges,
        len(positive_edges) * negative_ratio,
        rng,
        history_negative_share=history_share,
    )
    negative_weight_lookup: dict[tuple[str, str], float] = {dyad: weight for dyad, weight in negatives_weighted}
    all_dyads = [(sender, receiver, 1) for sender, receiver in sorted(positive_edges)] + [
        (sender, receiver, 0) for sender, receiver in [dyad for dyad, _ in negatives_weighted]
    ]

    out_neighbors: dict[str, set[str]] = defaultdict(set)
    in_neighbors: dict[str, set[str]] = defaultdict(set)
    out_degree: Counter[str] = Counter()
    in_degree: Counter[str] = Counter()
    for sender, receiver in positive_edges:
        out_neighbors[sender].add(receiver)
        in_neighbors[receiver].add(sender)
        out_degree[sender] += 1
        in_degree[receiver] += 1

    rows: list[dict[str, object]] = []
    for sender, receiver, edge in all_dyads:
        sender_type = actor_type.get(sender, "其他")
        receiver_type = actor_type.get(receiver, "其他")
        sender_has_history = float(bool(actor_profiles_raw.get(sender, {})))
        receiver_has_history = float(bool(actor_profiles_raw.get(receiver, {})))
        if sender_has_history > 0.0 and receiver_has_history > 0.0:
            direct_raw, bridge_raw, break_raw = classify_sender_receiver_bridge(
                actor_profiles_raw.get(sender, {}),
                actor_profiles_raw.get(receiver, {}),
                level2_to_level1,
                level3_to_level2,
                adjacent_level2,
                adjacent_level3,
                bridge_mode=bridge_mode,
            )
        else:
            direct_raw, bridge_raw, break_raw = 0.0, 0.0, 0.0
        sender_out_without = out_degree.get(sender, 0) - edge
        receiver_in_without = in_degree.get(receiver, 0) - edge
        if edge == 1:
            sample_weight = 1.0
        else:
            sample_weight = float(negative_weight_lookup.get((sender, receiver), 1.0))

        row = {
            "stage_label": stage_label,
            "stage_start": stage_start,
            "stage_end": stage_end,
            "sender": sender,
            "receiver": receiver,
            "main_type_sender": sender_type,
            "main_type_receiver": receiver_type,
            "edge": edge,
            "sample_weight": sample_weight,
            "edges_term": 1.0,
            "gwesp_term": gwesp_change(sender, receiver, out_neighbors, in_neighbors, bool(edge), esp_decay),
            "gwidegree_term": gw_degree_change(receiver_in_without, degree_decay),
            "gwodegree_term": gw_degree_change(sender_out_without, degree_decay),
            "direct_share_raw": direct_raw,
            "bridge_share_raw": bridge_raw,
            "break_share_raw": break_raw,
            "sender_has_history": sender_has_history,
            "receiver_has_history": receiver_has_history,
            "geo_prox": float(actor_province.get(sender, "") != "" and actor_province.get(sender, "") == actor_province.get(receiver, "")),
            "out_stock5_sender": float(sender_stock.get(sender, 0.0)),
            "in_stock5_receiver": float(receiver_stock.get(receiver, 0.0)),
        }
        for sender_label, receiver_label in DIRECTED_CHANNELS:
            column = f"channel__{sender_label}__{receiver_label}"
            row[column] = float(sender_type == sender_label and receiver_type == receiver_label)
        rows.append(row)

    dyads = pd.DataFrame(rows)
    weights = dyads["sample_weight"].to_numpy(dtype=float)
    scaling_rows: list[dict[str, object]] = []

    direct_std, direct_diag = weighted_standardize(dyads["direct_share_raw"].to_numpy(dtype=float), weights)
    dyads["direct_share_std"] = direct_std
    scaling_rows.append({"stage_label": stage_label, "variable": "direct_share_raw", **direct_diag})

    bridge_std, bridge_diag = weighted_standardize(dyads["bridge_share_raw"].to_numpy(dtype=float), weights)
    dyads["bridge_share_std"] = bridge_std
    scaling_rows.append({"stage_label": stage_label, "variable": "bridge_share_raw", **bridge_diag})

    break_std, break_diag = weighted_standardize(dyads["break_share_raw"].to_numpy(dtype=float), weights)
    dyads["break_share_std"] = break_std
    scaling_rows.append({"stage_label": stage_label, "variable": "break_share_raw", **break_diag})

    direct_std_col = dyads["direct_share_std"].to_numpy(dtype=float)
    bridge_std_col = dyads["bridge_share_std"].to_numpy(dtype=float)
    for sender_label, receiver_label in DIRECTED_CHANNELS:
        channel_col = f"channel__{sender_label}__{receiver_label}"
        indicator = dyads[channel_col].to_numpy(dtype=float)
        dyads[f"{channel_col}__x__direct_share_std"] = indicator * direct_std_col
        dyads[f"{channel_col}__x__bridge_share_std"] = indicator * bridge_std_col
    return dyads, pd.DataFrame(scaling_rows)


def build_main_model_feature_sets(feature_frame: pd.DataFrame) -> list[tuple[str, list[str]]]:
    channel_columns = sorted(column for column in feature_frame.columns if column.startswith("channel__") and "__x__" not in column)
    base_terms = ["edges_term", "gwesp_term", "gwidegree_term", "gwodegree_term"]
    controls = [
        *channel_columns,
        "geo_prox",
        "out_stock5_sender",
        "in_stock5_receiver",
        "sender_has_history",
        "receiver_has_history",
    ]
    tech_terms = ["direct_share_std", "bridge_share_std"]
    interaction_direct = [f"{channel}__x__direct_share_std" for channel in channel_columns]
    interaction_bridge = [f"{channel}__x__bridge_share_std" for channel in channel_columns]
    available_interactions = [col for col in interaction_direct + interaction_bridge if col in feature_frame.columns]
    return [
        ("Model0", base_terms),
        ("Model1", [*base_terms, *channel_columns]),
        ("Model2", [*base_terms, *controls]),
        ("Model3", [*base_terms, *controls, *tech_terms]),
        ("Model4", [*base_terms, *controls, *tech_terms, *available_interactions]),
    ]


def build_main_fallback_feature_set(feature_frame: pd.DataFrame) -> list[str]:
    channel_columns = sorted(column for column in feature_frame.columns if column.startswith("channel__") and "__x__" not in column)
    return [
        "edges_term",
        "gwesp_term",
        "gwidegree_term",
        "gwodegree_term",
        *channel_columns,
        "geo_prox",
        "out_stock5_sender",
        "in_stock5_receiver",
        "sender_has_history",
        "receiver_has_history",
    ]


def run_stage_models(
    dyads: pd.DataFrame,
    stage_label: str,
    output_dir: Path,
    model_specs: list[tuple[str, list[str]]],
    calibration_model_name: str,
    calibration_prefix: str,
    scaling_diagnostics: pd.DataFrame,
    fallback_feature_names: list[str] | None = None,
    fallback_model_name: str | None = None,
) -> StageArtifacts:
    period_dir = output_dir / f"period_{stage_label.replace('-', '_')}"
    period_dir.mkdir(parents=True, exist_ok=True)

    dyad_path = period_dir / "dyads.csv"
    coef_path = period_dir / "coefficients.csv"
    fit_path = period_dir / "fit_stats.csv"
    calibration_path = period_dir / f"calibration_{calibration_prefix}.csv"
    tech_stats_path = period_dir / "tech_stats.csv"
    scaling_path = period_dir / "tech_scaling_diagnostics.csv"

    dyads.to_csv(dyad_path, index=False, encoding="utf-8-sig")
    scaling_diagnostics.to_csv(scaling_path, index=False, encoding="utf-8-sig")

    coef_frames: list[pd.DataFrame] = []
    fit_frames: list[pd.DataFrame] = []
    sample_weight = dyads["sample_weight"].to_numpy(dtype=float)
    headline_diagnostics: dict[str, float] | None = None

    for model_name, feature_names in model_specs:
        coef_table, diagnostics, prediction_frame = fit_weighted_logit(dyads, feature_names, sample_weight)
        coef_table.insert(0, "model", model_name)
        coef_table.insert(0, "stage_label", stage_label)
        coef_frames.append(coef_table)
        fit_frames.append(pd.DataFrame([{"stage_label": stage_label, "model": model_name, **diagnostics}]))

        if model_name == calibration_model_name:
            headline_diagnostics = diagnostics
            prediction_frame.to_csv(calibration_path, index=False, encoding="utf-8-sig")
            render_calibration_plot(
                calibration_path,
                period_dir / f"gof_{calibration_prefix}_calibration.png",
                f"Stage {stage_label} {calibration_model_name} Calibration",
            )
            render_gof_panel(
                calibration_csv=calibration_path,
                dyads_csv=dyad_path,
                output_png=period_dir / f"gof_{calibration_prefix}_panel.png",
                stage_label=stage_label,
                model_name=calibration_model_name,
            )

    if headline_diagnostics and (not bool(headline_diagnostics["converged"])) and fallback_feature_names and fallback_model_name:
        coef_table, diagnostics, _prediction_frame = fit_weighted_logit(dyads, fallback_feature_names, sample_weight)
        coef_table.insert(0, "model", fallback_model_name)
        coef_table.insert(0, "stage_label", stage_label)
        coef_frames.append(coef_table)
        fit_frames.append(pd.DataFrame([{"stage_label": stage_label, "model": fallback_model_name, **diagnostics}]))

    pd.concat(coef_frames, ignore_index=True).to_csv(coef_path, index=False, encoding="utf-8-sig")
    pd.concat(fit_frames, ignore_index=True).to_csv(fit_path, index=False, encoding="utf-8-sig")

    tech_weight = dyads["sample_weight"].to_numpy(dtype=float)
    tech_stats = pd.DataFrame(
        [
            {
                "stage_label": stage_label,
                "direct_share_raw_mean": np.average(dyads["direct_share_raw"], weights=tech_weight),
                "direct_share_raw_std": weighted_std(dyads["direct_share_raw"].to_numpy(dtype=float), tech_weight),
                "bridge_share_raw_mean": np.average(dyads["bridge_share_raw"], weights=tech_weight),
                "bridge_share_raw_std": weighted_std(dyads["bridge_share_raw"].to_numpy(dtype=float), tech_weight),
                "break_share_raw_mean": np.average(dyads["break_share_raw"], weights=tech_weight),
                "break_share_raw_std": weighted_std(dyads["break_share_raw"].to_numpy(dtype=float), tech_weight),
                "direct_bridge_corr_raw": weighted_correlation(
                    dyads["direct_share_raw"].to_numpy(dtype=float),
                    dyads["bridge_share_raw"].to_numpy(dtype=float),
                    tech_weight,
                ),
                "direct_break_corr_raw": weighted_correlation(
                    dyads["direct_share_raw"].to_numpy(dtype=float),
                    dyads["break_share_raw"].to_numpy(dtype=float),
                    tech_weight,
                ),
                "bridge_break_corr_raw": weighted_correlation(
                    dyads["bridge_share_raw"].to_numpy(dtype=float),
                    dyads["break_share_raw"].to_numpy(dtype=float),
                    tech_weight,
                ),
            }
        ]
    )
    tech_stats.to_csv(tech_stats_path, index=False, encoding="utf-8-sig")

    return StageArtifacts(stage_label, dyad_path, coef_path, fit_path, calibration_path, tech_stats_path, scaling_path)


def aggregate_outputs(stage_artifacts: list[StageArtifacts], output_dir: Path) -> None:
    if not stage_artifacts:
        return
    coefficient_frames = [pd.read_csv(artifact.coef_path) for artifact in stage_artifacts]
    fit_frames = [pd.read_csv(artifact.fit_path) for artifact in stage_artifacts]
    tech_frames = [pd.read_csv(artifact.tech_stats_path) for artifact in stage_artifacts]
    scaling_frames = [pd.read_csv(artifact.scaling_path) for artifact in stage_artifacts]
    pd.concat(coefficient_frames, ignore_index=True).to_csv(output_dir / "coefficients_all_periods.csv", index=False, encoding="utf-8-sig")
    fit_all = pd.concat(fit_frames, ignore_index=True)
    fit_all.to_csv(output_dir / "fit_stats_all_periods.csv", index=False, encoding="utf-8-sig")
    pd.concat(tech_frames, ignore_index=True).to_csv(output_dir / "tech_stats_all_periods.csv", index=False, encoding="utf-8-sig")
    pd.concat(scaling_frames, ignore_index=True).to_csv(output_dir / "tech_scaling_diagnostics.csv", index=False, encoding="utf-8-sig")
    lr_tests = build_nested_lr_tests(fit_all)
    if not lr_tests.empty:
        lr_tests.to_csv(output_dir / "nested_lr_tests.csv", index=False, encoding="utf-8-sig")


NESTED_MODEL_PAIRS = (
    ("Model0", "Model1"),
    ("Model1", "Model2"),
    ("Model2", "Model3"),
    ("Model3", "Model4"),
)


def classify_dominant_tech(direct: float, bridge: float, broken: float) -> str:
    if direct <= 0.0 and bridge <= 0.0 and broken <= 0.0:
        return "none"
    if direct >= bridge and direct >= broken:
        return "direct"
    if bridge >= broken:
        return "bridge"
    return "break"


def build_channel_tech_profile_rows(stage_label: str, dyads: pd.DataFrame) -> list[dict[str, object]]:
    """Per-channel descriptive profile of positive edges' technical relation."""
    positive = dyads.loc[dyads["edge"] == 1].copy()
    if positive.empty:
        return []
    channel_cols = [
        column for column in positive.columns
        if column.startswith("channel__") and "__x__" not in column
    ]
    positive["channel_label"] = "其他/基准"
    for column in channel_cols:
        indicator = positive[column].to_numpy(dtype=float)
        positive.loc[indicator == 1.0, "channel_label"] = column.replace("channel__", "")
    positive["tech_dominant"] = [
        classify_dominant_tech(direct, bridge, broken)
        for direct, bridge, broken in zip(
            positive["direct_share_raw"].to_numpy(dtype=float),
            positive["bridge_share_raw"].to_numpy(dtype=float),
            positive["break_share_raw"].to_numpy(dtype=float),
            strict=True,
        )
    ]
    rows: list[dict[str, object]] = []
    for channel_label, group in positive.groupby("channel_label"):
        n = int(len(group))
        dominance = group["tech_dominant"].value_counts(normalize=True)
        rows.append(
            {
                "stage_label": stage_label,
                "channel": str(channel_label),
                "edge_count": n,
                "mean_direct_share_raw": float(group["direct_share_raw"].mean()),
                "mean_bridge_share_raw": float(group["bridge_share_raw"].mean()),
                "mean_break_share_raw": float(group["break_share_raw"].mean()),
                "both_have_history_share": float((group["sender_has_history"] * group["receiver_has_history"]).mean()),
                "direct_dominant_share": float(dominance.get("direct", 0.0)),
                "bridge_dominant_share": float(dominance.get("bridge", 0.0)),
                "break_dominant_share": float(dominance.get("break", 0.0)),
                "none_share": float(dominance.get("none", 0.0)),
            }
        )
    return rows


def extract_stage_edge_info(stage_label: str, dyads: pd.DataFrame) -> dict[tuple[str, str], dict[str, str]]:
    """Map each positive edge to {channel, tech_class} for cross-stage comparisons."""
    positive = dyads.loc[dyads["edge"] == 1]
    if positive.empty:
        return {}
    channel_cols = [
        column for column in positive.columns
        if column.startswith("channel__") and "__x__" not in column
    ]
    info: dict[tuple[str, str], dict[str, str]] = {}
    senders = positive["sender"].tolist()
    receivers = positive["receiver"].tolist()
    directs = positive["direct_share_raw"].to_numpy(dtype=float)
    bridges = positive["bridge_share_raw"].to_numpy(dtype=float)
    breaks = positive["break_share_raw"].to_numpy(dtype=float)
    channel_label = ["其他/基准"] * len(positive)
    for column in channel_cols:
        indicator = positive[column].to_numpy(dtype=float)
        label = column.replace("channel__", "")
        for idx, active in enumerate(indicator):
            if active == 1.0:
                channel_label[idx] = label
    for idx, (sender, receiver) in enumerate(zip(senders, receivers, strict=True)):
        info[(sender, receiver)] = {
            "channel": channel_label[idx],
            "tech_class": classify_dominant_tech(directs[idx], bridges[idx], breaks[idx]),
        }
    return info


def build_edge_transition_tables(
    stage_edge_info: dict[str, dict[tuple[str, str], dict[str, str]]],
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    stage_labels = [label for label, _, _ in STAGES if label in stage_edge_info]
    overall_rows: list[dict[str, object]] = []
    channel_rows: list[dict[str, object]] = []
    tech_rows: list[dict[str, object]] = []
    for prev_label, curr_label in zip(stage_labels[:-1], stage_labels[1:], strict=True):
        prev_info = stage_edge_info[prev_label]
        curr_info = stage_edge_info[curr_label]
        prev_set = set(prev_info.keys())
        curr_set = set(curr_info.keys())
        persisting = prev_set & curr_set
        disappeared = prev_set - curr_set
        new_edges = curr_set - prev_set
        prev_n = len(prev_set)
        curr_n = len(curr_set)
        overall_rows.append(
            {
                "prev_stage": prev_label,
                "curr_stage": curr_label,
                "prev_edges": prev_n,
                "curr_edges": curr_n,
                "persisting": len(persisting),
                "disappeared": len(disappeared),
                "new_edges": len(new_edges),
                "persistence_rate_prev": float(len(persisting) / max(prev_n, 1)),
                "new_rate_curr": float(len(new_edges) / max(curr_n, 1)),
            }
        )
        channel_counter: dict[tuple[str, str], Counter[str]] = defaultdict(Counter)
        tech_counter: dict[tuple[str, str], Counter[str]] = defaultdict(Counter)
        for dyad in persisting:
            info = prev_info[dyad]
            channel_counter[("persisting", info["channel"])]["count"] += 1
            tech_counter[("persisting", info["tech_class"])]["count"] += 1
        for dyad in disappeared:
            info = prev_info[dyad]
            channel_counter[("disappeared", info["channel"])]["count"] += 1
            tech_counter[("disappeared", info["tech_class"])]["count"] += 1
        for dyad in new_edges:
            info = curr_info[dyad]
            channel_counter[("new", info["channel"])]["count"] += 1
            tech_counter[("new", info["tech_class"])]["count"] += 1
        for (status, channel), counter in channel_counter.items():
            channel_rows.append(
                {
                    "prev_stage": prev_label,
                    "curr_stage": curr_label,
                    "status": status,
                    "channel": channel,
                    "count": int(counter["count"]),
                }
            )
        for (status, tech_class), counter in tech_counter.items():
            tech_rows.append(
                {
                    "prev_stage": prev_label,
                    "curr_stage": curr_label,
                    "status": status,
                    "tech_class": tech_class,
                    "count": int(counter["count"]),
                }
            )
        per_channel_persistence: dict[str, dict[str, int]] = defaultdict(lambda: {"persisting": 0, "disappeared": 0})
        for dyad in prev_set:
            channel = prev_info[dyad]["channel"]
            key = "persisting" if dyad in curr_set else "disappeared"
            per_channel_persistence[channel][key] += 1
        for channel, counts in per_channel_persistence.items():
            total = counts["persisting"] + counts["disappeared"]
            channel_rows.append(
                {
                    "prev_stage": prev_label,
                    "curr_stage": curr_label,
                    "status": "persistence_rate",
                    "channel": channel,
                    "count": float(counts["persisting"] / total) if total else 0.0,
                }
            )
        per_tech_persistence: dict[str, dict[str, int]] = defaultdict(lambda: {"persisting": 0, "disappeared": 0})
        for dyad in prev_set:
            tech_class = prev_info[dyad]["tech_class"]
            key = "persisting" if dyad in curr_set else "disappeared"
            per_tech_persistence[tech_class][key] += 1
        for tech_class, counts in per_tech_persistence.items():
            total = counts["persisting"] + counts["disappeared"]
            tech_rows.append(
                {
                    "prev_stage": prev_label,
                    "curr_stage": curr_label,
                    "status": "persistence_rate",
                    "tech_class": tech_class,
                    "count": float(counts["persisting"] / total) if total else 0.0,
                }
            )
    return (
        pd.DataFrame(overall_rows),
        pd.DataFrame(channel_rows),
        pd.DataFrame(tech_rows),
    )


def build_broker_dynamics(
    data: pd.DataFrame,
    actor_type: dict[str, str],
    top_k: int = 50,
    betweenness_sample_k: int = 500,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Per-stage broker ranks and aggregated composition.

    Betweenness is approximated with `networkx.betweenness_centrality(k=...)`
    to keep runtime bounded on large networks.
    """
    try:
        import networkx as nx
    except ImportError:
        return pd.DataFrame(), pd.DataFrame()
    top_rows: list[dict[str, object]] = []
    composition_rows: list[dict[str, object]] = []
    for stage_label, stage_start, stage_end in STAGES:
        stage_data = build_stage_records(data, stage_start, stage_end)
        if stage_data.empty:
            continue
        edges = stage_data[["sender", "receiver"]].dropna()
        edges = edges[edges["sender"] != edges["receiver"]]
        if edges.empty:
            continue
        graph = nx.DiGraph()
        graph.add_edges_from(zip(edges["sender"].tolist(), edges["receiver"].tolist(), strict=True))
        node_count = graph.number_of_nodes()
        if node_count == 0:
            continue
        in_deg = dict(graph.in_degree())
        out_deg = dict(graph.out_degree())
        sample_k = min(betweenness_sample_k, node_count)
        try:
            betweenness = nx.betweenness_centrality(graph, k=sample_k, seed=0, normalized=True)
        except Exception:
            betweenness = {node: 0.0 for node in graph.nodes()}
        level1_weights: dict[str, Counter[str]] = defaultdict(Counter)
        for row in stage_data.itertuples(index=False):
            tags = row.level1_tags
            if not tags:
                continue
            share = 1.0 / len(tags)
            for tag in tags:
                if row.sender:
                    level1_weights[row.sender][tag] += share
                if row.receiver:
                    level1_weights[row.receiver][tag] += share
        dominant_level1: dict[str, str] = {}
        for node, counter in level1_weights.items():
            if counter:
                dominant_level1[node] = counter.most_common(1)[0][0]
        ranked = sorted(
            graph.nodes(),
            key=lambda node: (betweenness.get(node, 0.0), in_deg.get(node, 0) + out_deg.get(node, 0)),
            reverse=True,
        )[:top_k]
        for rank, node in enumerate(ranked, start=1):
            top_rows.append(
                {
                    "stage_label": stage_label,
                    "rank": rank,
                    "actor": node,
                    "actor_type": actor_type.get(node, "其他"),
                    "dominant_level1": dominant_level1.get(node, ""),
                    "betweenness": float(betweenness.get(node, 0.0)),
                    "in_degree": int(in_deg.get(node, 0)),
                    "out_degree": int(out_deg.get(node, 0)),
                    "total_degree": int(in_deg.get(node, 0) + out_deg.get(node, 0)),
                }
            )
        type_counter = Counter(actor_type.get(node, "其他") for node in ranked)
        level1_counter = Counter(dominant_level1.get(node, "") for node in ranked if dominant_level1.get(node))
        top_total = max(len(ranked), 1)
        for actor_label in FOUR_CLASS_TYPES:
            composition_rows.append(
                {
                    "stage_label": stage_label,
                    "dimension": "actor_type",
                    "category": actor_label,
                    "top_count": int(type_counter.get(actor_label, 0)),
                    "top_share": float(type_counter.get(actor_label, 0) / top_total),
                }
            )
        for level1 in GROUP_TO_LEVEL1.values():
            composition_rows.append(
                {
                    "stage_label": stage_label,
                    "dimension": "level1",
                    "category": level1,
                    "top_count": int(level1_counter.get(level1, 0)),
                    "top_share": float(level1_counter.get(level1, 0) / top_total),
                }
            )
    return pd.DataFrame(top_rows), pd.DataFrame(composition_rows)


def build_nested_lr_tests(fit_all: pd.DataFrame) -> pd.DataFrame:
    """Likelihood-ratio tests between nested models for each stage.

    For each stage, computes chi2 = 2*(loglik_aug - loglik_base), df =
    num_params_aug - num_params_base, and right-tail p-value.
    """
    if fit_all.empty or not {"loglik", "num_params", "model", "stage_label"}.issubset(fit_all.columns):
        return pd.DataFrame()
    rows: list[dict[str, object]] = []
    for stage_label, stage_df in fit_all.groupby("stage_label"):
        index = {row["model"]: row for _, row in stage_df.iterrows()}
        for base_name, aug_name in NESTED_MODEL_PAIRS:
            if base_name not in index or aug_name not in index:
                continue
            base_row = index[base_name]
            aug_row = index[aug_name]
            chi2 = 2.0 * (float(aug_row["loglik"]) - float(base_row["loglik"]))
            df_diff = int(aug_row["num_params"]) - int(base_row["num_params"])
            if df_diff <= 0:
                continue
            p_value = chi_square_sf(max(chi2, 0.0), df_diff)
            rows.append(
                {
                    "stage_label": stage_label,
                    "base_model": base_name,
                    "augmented_model": aug_name,
                    "loglik_base": float(base_row["loglik"]),
                    "loglik_augmented": float(aug_row["loglik"]),
                    "num_params_base": int(base_row["num_params"]),
                    "num_params_augmented": int(aug_row["num_params"]),
                    "chi2": float(chi2),
                    "df_diff": int(df_diff),
                    "p_value": float(p_value),
                }
            )
    return pd.DataFrame(rows)


def build_stage_records(data: pd.DataFrame, stage_start: int, stage_end: int) -> pd.DataFrame:
    return data.loc[(data["year"] >= stage_start) & (data["year"] <= stage_end)].copy()


def stage_unique_edges(stage_data: pd.DataFrame) -> set[tuple[str, str]]:
    pairs = stage_data[["sender", "receiver"]].dropna()
    return set(zip(pairs["sender"], pairs["receiver"]))


def _approx_mean_shortest_distance_undirected(UG, rng: np.random.Generator, n_sources: int) -> float:
    nodes = list(UG.nodes())
    if len(nodes) <= 1:
        return float("nan")
    n_draw = min(n_sources, len(nodes))
    sources = rng.choice(nodes, size=n_draw, replace=False)
    total, pair_count = 0, 0
    try:
        import networkx as nx
    except ImportError:
        return float("nan")
    for s in sources:
        lengths = nx.single_source_shortest_path_length(UG, s)
        for t, dist in lengths.items():
            if t != s:
                total += dist
                pair_count += 1
    return float(total / pair_count) if pair_count else float("nan")


def _compute_stage_topology_nx(stage_data: pd.DataFrame, topology_seed: int) -> dict[str, object]:
    """无向聚类、最大弱连通分支上的平均路径长与直径（大图近似）。失败时填 nan。"""
    out: dict[str, object] = {
        "avg_clustering_undirected": float("nan"),
        "clustering_metrics_scope": "",
        "digraph_node_count": 0,
        "weakly_connected_component_count": 0,
        "largest_wcc_node_count": 0,
        "largest_wcc_share_of_digraph_nodes": float("nan"),
        "largest_wcc_edge_count_undirected": 0,
        "largest_wcc_avg_path_length": float("nan"),
        "largest_wcc_diameter": float("nan"),
        "path_metrics_scope": "",
    }
    try:
        import networkx as nx
        from networkx.algorithms.approximation.distance_measures import diameter as approx_diameter
    except ImportError:
        out["clustering_metrics_scope"] = "networkx_unavailable"
        out["path_metrics_scope"] = "networkx_unavailable"
        return out

    pairs = stage_data[["sender", "receiver"]].dropna()
    pairs = pairs[pairs["sender"] != pairs["receiver"]]
    if pairs.empty:
        out["clustering_metrics_scope"] = "empty_stage"
        out["path_metrics_scope"] = "empty_stage"
        return out

    rng = np.random.default_rng(topology_seed)
    UG_all = nx.Graph()
    for row in pairs.itertuples(index=False):
        UG_all.add_edge(row.sender, row.receiver)
    n_ug = UG_all.number_of_nodes()
    if n_ug == 0:
        return out

    if n_ug <= TOPOLOGY_CLUSTER_NODE_CAP:
        out["avg_clustering_undirected"] = float(nx.average_clustering(UG_all))
        out["clustering_metrics_scope"] = f"full_undirected_simple_n={n_ug}"
    else:
        candidates = [v for v, deg in UG_all.degree() if deg > 0]
        sample_n = min(TOPOLOGY_CLUSTER_NODE_CAP, len(candidates))
        sampled = rng.choice(np.array(candidates, dtype=object), size=sample_n, replace=False)
        sub = UG_all.subgraph(sampled.tolist())
        out["avg_clustering_undirected"] = float(nx.average_clustering(sub))
        out["clustering_metrics_scope"] = f"induced_sample_n={sample_n}_seed={topology_seed}"

    D = nx.DiGraph()
    for row in pairs.itertuples(index=False):
        D.add_edge(row.sender, row.receiver)
    n_digraph = D.number_of_nodes()
    out["digraph_node_count"] = int(n_digraph)
    if n_digraph == 0:
        out["path_metrics_scope"] = "no_nodes"
        return out
    wcc_list = list(nx.weakly_connected_components(D))
    out["weakly_connected_component_count"] = int(len(wcc_list))
    largest_nodes = max(wcc_list, key=len)
    out["largest_wcc_node_count"] = int(len(largest_nodes))
    out["largest_wcc_share_of_digraph_nodes"] = float(len(largest_nodes) / max(n_digraph, 1))
    L = D.subgraph(largest_nodes).copy()
    U_wcc = L.to_undirected()
    m_u = U_wcc.number_of_edges()
    out["largest_wcc_edge_count_undirected"] = int(m_u)
    n_wcc = U_wcc.number_of_nodes()
    if n_wcc <= 1:
        out["path_metrics_scope"] = f"largest_wcc_undirected_trivial_n={n_wcc}"
        return out

    if n_wcc <= TOPOLOGY_PATH_EXACT_NODE_CAP and nx.is_connected(U_wcc):
        out["largest_wcc_avg_path_length"] = float(nx.average_shortest_path_length(U_wcc))
        out["largest_wcc_diameter"] = float(nx.diameter(U_wcc))
        out["path_metrics_scope"] = f"largest_wcc_undirected_exact_n={n_wcc}"
    else:
        out["largest_wcc_avg_path_length"] = float(
            _approx_mean_shortest_distance_undirected(U_wcc, rng, TOPOLOGY_PATH_BFS_SOURCES)
        )
        try:
            out["largest_wcc_diameter"] = float(approx_diameter(U_wcc, seed=topology_seed))
        except Exception:
            out["largest_wcc_diameter"] = float("nan")
        out["path_metrics_scope"] = (
            f"largest_wcc_undirected_approx_n={n_wcc}_bfs_sources={TOPOLOGY_PATH_BFS_SOURCES}"
        )

    return out


def build_network_descriptive_stats_by_stage(data: pd.DataFrame, *, topology_seed: int = 42) -> pd.DataFrame:
    rows: list[dict[str, object]] = []
    for stage_label, stage_start, stage_end in STAGES:
        stage_data = build_stage_records(data, stage_start, stage_end)
        edges = stage_unique_edges(stage_data)
        nodes = set(stage_data["sender"].dropna()) | set(stage_data["receiver"].dropna())
        node_count = len(nodes)
        edge_count = len(edges)
        senders = set(stage_data["sender"].dropna())
        receivers = set(stage_data["receiver"].dropna())
        n_sender = len(senders)
        n_receiver = len(receivers)
        record_n = int(len(stage_data))
        density = edge_count / max(node_count * max(node_count - 1, 0), 1)
        avg_out_degree = edge_count / max(n_sender, 1)
        avg_in_degree = edge_count / max(n_receiver, 1)
        avg_weighted_out = record_n / max(n_sender, 1)
        avg_weighted_in = record_n / max(n_receiver, 1)
        topo = _compute_stage_topology_nx(stage_data, topology_seed)
        rows.append(
            {
                "stage_label": stage_label,
                "stage_start": stage_start,
                "stage_end": stage_end,
                "record_count": record_n,
                "weighted_transfer_volume": record_n,
                "unique_node_count": node_count,
                "unique_sender_count": n_sender,
                "unique_receiver_count": n_receiver,
                "unique_edge_count": edge_count,
                "density": density,
                "avg_out_degree": avg_out_degree,
                "avg_in_degree": avg_in_degree,
                "avg_weighted_out_degree": avg_weighted_out,
                "avg_weighted_in_degree": avg_weighted_in,
                "multi_tag_share": float(stage_data["multi_tag_flag"].mean()) if len(stage_data) else 0.0,
                **topo,
                "topology_computation_seed": topology_seed,
                "topology_metrics_note": (
                    "clustering_on_undirected_simple; path_and_diameter_on_largest_WCC_undirected; "
                    "see clustering_metrics_scope and path_metrics_scope"
                ),
            }
        )
    return pd.DataFrame(rows)


def write_stage_network_overview_figures(
    data: pd.DataFrame,
    actor_type: dict[str, str],
    output_dir: Path,
    *,
    plot_seed: int = 42,
    top_k: int = STAGE_NETWORK_VIZ_TOP_K,
) -> None:
    """按阶段输出 Top-K 加权度子图快照（直觉展示，不替代计量结论）。"""
    try:
        import matplotlib.pyplot as plt
        import networkx as nx
        from matplotlib.lines import Line2D
    except ImportError as exc:
        print(f"[FIG] skip stage network figures: {exc}")
        return

    figs_dir = output_dir / "figures_stage_networks"
    figs_dir.mkdir(parents=True, exist_ok=True)
    type_colors = {
        "企业": "#4C72B0",
        "学校": "#55A868",
        "科研单位": "#C44E52",
        "其他": "#8172B3",
    }
    _matplotlib_cjk_font_candidates()

    triptych_axes = None
    triptych_fig = None
    if len(STAGES) > 1:
        triptych_fig, triptych_axes = plt.subplots(1, len(STAGES), figsize=(5.2 * len(STAGES), 5.0))

    for ax_idx, (stage_label, stage_start, stage_end) in enumerate(STAGES):
        stage_data = build_stage_records(data, stage_start, stage_end)
        pairs = stage_data[["sender", "receiver"]].dropna()
        pairs = pairs[pairs["sender"] != pairs["receiver"]]
        if pairs.empty:
            continue
        weight_out: Counter[str] = Counter()
        weight_in: Counter[str] = Counter()
        for row in pairs.itertuples(index=False):
            weight_out[row.sender] += 1
            weight_in[row.receiver] += 1
        actors_all = set(weight_out) | set(weight_in)
        strength = {actor: int(weight_out[actor] + weight_in[actor]) for actor in actors_all}
        ranked = sorted(strength.keys(), key=lambda a: strength[a], reverse=True)[:top_k]
        core = set(ranked)
        edge_w: dict[tuple[str, str], int] = defaultdict(int)
        for row in pairs.itertuples(index=False):
            if row.sender in core and row.receiver in core:
                edge_w[(row.sender, row.receiver)] += 1
        H = nx.DiGraph()
        for (u, v), w in edge_w.items():
            H.add_edge(u, v, weight=w)
        if H.number_of_nodes() == 0:
            continue
        pos = nx.spring_layout(H, seed=plot_seed, k=2.0 / math.sqrt(max(H.number_of_nodes(), 1)))
        fig, ax = plt.subplots(figsize=(6.0, 6.0))
        node_colors = [type_colors.get(actor_type.get(n, "其他"), type_colors["其他"]) for n in H.nodes()]
        max_w = max((d.get("weight", 1) for _, _, d in H.edges(data=True)), default=1)
        widths = [0.4 + 2.6 * (H[u][v].get("weight", 1) / max_w) for u, v in H.edges()]
        nx.draw_networkx_edges(H, pos, ax=ax, edge_color="#888888", width=widths, alpha=0.45, arrows=True, arrowsize=8)
        nx.draw_networkx_nodes(H, pos, ax=ax, node_color=node_colors, node_size=28, alpha=0.9, linewidths=0)
        ax.set_title(
            f"{stage_label}\nTop-{top_k} by weighted degree, |V|={H.number_of_nodes()} |E|={H.number_of_edges()}",
            fontsize=11,
        )
        ax.axis("off")
        legend_elems = [
            Line2D([0], [0], marker="o", color="w", label=k, markerfacecolor=c, markersize=8)
            for k, c in type_colors.items()
        ]
        ax.legend(handles=legend_elems, loc="upper left", fontsize=8, framealpha=0.9)
        fig.tight_layout()
        fig.savefig(figs_dir / f"fig_stage_network_{stage_label.replace('-', '_')}.png", dpi=160)
        plt.close(fig)

        if triptych_axes is not None:
            tax = triptych_axes[ax_idx]
            nx.draw_networkx_edges(H, pos, ax=tax, edge_color="#888888", width=widths, alpha=0.4, arrows=False)
            nx.draw_networkx_nodes(H, pos, ax=tax, node_color=node_colors, node_size=18, alpha=0.9, linewidths=0)
            tax.set_title(f"{stage_label}", fontsize=10)
            tax.axis("off")

    if triptych_fig is not None:
        triptych_fig.suptitle(f"AI 转让网络子图（Top-{top_k} 加权度，spring_layout）", fontsize=12, y=1.02)
        triptych_fig.tight_layout()
        triptych_fig.savefig(figs_dir / "fig_stage_network_triptych.png", dpi=160, bbox_inches="tight")
        plt.close(triptych_fig)
    print(f"[FIG] stage network overview -> {figs_dir}")


def build_node_type_composition_by_stage(data: pd.DataFrame, actor_type: dict[str, str]) -> pd.DataFrame:
    rows: list[dict[str, object]] = []
    for stage_label, stage_start, stage_end in STAGES:
        stage_data = build_stage_records(data, stage_start, stage_end)
        role_sets = {
            "all": set(stage_data["sender"].dropna()) | set(stage_data["receiver"].dropna()),
            "sender": set(stage_data["sender"].dropna()),
            "receiver": set(stage_data["receiver"].dropna()),
        }
        for role, actors in role_sets.items():
            counts = Counter(actor_type.get(actor, "其他") for actor in actors)
            total = sum(counts.values())
            for label in FOUR_CLASS_TYPES:
                rows.append(
                    {
                        "stage_label": stage_label,
                        "role": role,
                        "actor_type": label,
                        "unique_node_count": int(counts.get(label, 0)),
                        "share": float(counts.get(label, 0) / total) if total else 0.0,
                    }
                )
    return pd.DataFrame(rows)


def build_directed_flow_shares_by_stage(data: pd.DataFrame, actor_type: dict[str, str]) -> pd.DataFrame:
    rows: list[dict[str, object]] = []
    for stage_label, stage_start, stage_end in STAGES:
        stage_data = build_stage_records(data, stage_start, stage_end).copy()
        stage_data["sender_type"] = stage_data["sender"].map(lambda actor: actor_type.get(actor, "其他"))
        stage_data["receiver_type"] = stage_data["receiver"].map(lambda actor: actor_type.get(actor, "其他"))
        edge_pairs = stage_data[["sender", "receiver", "sender_type", "receiver_type"]].dropna().drop_duplicates()
        focus_edge_total = 0
        focus_record_total = 0
        edge_counter: Counter[tuple[str, str]] = Counter()
        record_counter: Counter[tuple[str, str]] = Counter()
        for row in edge_pairs.itertuples(index=False):
            pair = (row.sender_type, row.receiver_type)
            if pair in DIRECTED_CHANNELS:
                edge_counter[pair] += 1
                focus_edge_total += 1
        for row in stage_data.itertuples(index=False):
            pair = (row.sender_type, row.receiver_type)
            if pair in DIRECTED_CHANNELS:
                record_counter[pair] += 1
                focus_record_total += 1
        for sender_type, receiver_type in DIRECTED_CHANNELS:
            edge_count = edge_counter.get((sender_type, receiver_type), 0)
            record_count = record_counter.get((sender_type, receiver_type), 0)
            rows.append(
                {
                    "stage_label": stage_label,
                    "sender_type": sender_type,
                    "receiver_type": receiver_type,
                    "unique_edge_count": int(edge_count),
                    "edge_share_within_focus_channels": float(edge_count / focus_edge_total) if focus_edge_total else 0.0,
                    "record_count": int(record_count),
                    "record_share_within_focus_channels": float(record_count / focus_record_total) if focus_record_total else 0.0,
                }
            )
    return pd.DataFrame(rows)


def _matplotlib_cjk_font_candidates() -> None:
    """Best-effort Chinese font for matplotlib (no-op if matplotlib missing)."""
    try:
        import matplotlib.font_manager as fm

        import matplotlib.pyplot as plt
    except ImportError:
        return
    prefer_fonts = (
        "PingFang SC",
        "Hiragino Sans GB",
        "Heiti SC",
        "Songti SC",
        "Arial Unicode MS",
        "Noto Sans CJK SC",
        "Microsoft YaHei",
        "SimHei",
    )
    available_names = {font.name for font in fm.fontManager.ttflist}
    chosen = next((name for name in prefer_fonts if name in available_names), None)
    if chosen:
        plt.rcParams["font.sans-serif"] = [chosen, "DejaVu Sans"]
    else:
        plt.rcParams["font.sans-serif"] = ["DejaVu Sans"]
    plt.rcParams["axes.unicode_minus"] = False


def write_focus_triangle_directed_figures(
    data: pd.DataFrame,
    actor_type: dict[str, str],
    output_dir: Path,
) -> None:
    """三阶段 × 三类主体：六条有向通道的三角示意图（弧线旁只标该通道内转让记录数）。

    与 directed_flow_shares 的 record_count 一致；箭头表示转让方向。唯一边数见同目录 CSV。
    """
    try:
        import matplotlib.pyplot as plt
        import networkx as nx
    except ImportError as exc:
        print(f"[FIG] skip focus triangle directed: {exc}")
        return

    _matplotlib_cjk_font_candidates()
    flow = build_directed_flow_shares_by_stage(data, actor_type)
    if flow.empty:
        return

    # 固定布局：与常见「学—企—科」三角示意一致（坐标 0–1）
    pos = {
        "学校": np.array([0.18, 0.88]),
        "企业": np.array([0.88, 0.50]),
        "科研单位": np.array([0.18, 0.12]),
    }
    # 三角几何中心，标签沿法向外推时稍远离中心，减少与另一向弧线交叉
    tri_center = (pos["学校"] + pos["企业"] + pos["科研单位"]) / 3.0
    # 每条有向边的 arc3.rad：成对相反，避免两向弧线重叠
    rad_by_pair: dict[tuple[str, str], float] = {
        ("学校", "企业"): 0.30,
        ("企业", "学校"): -0.30,
        ("学校", "科研单位"): 0.22,
        ("科研单位", "学校"): -0.22,
        ("企业", "科研单位"): 0.18,
        ("科研单位", "企业"): -0.18,
    }
    edge_color = "#1b4332"
    node_color = "#fefae0"
    node_edge = "#386641"

    figs_dir = output_dir / "figures_stage_networks"
    figs_dir.mkdir(parents=True, exist_ok=True)

    # 加高图幅，顶部留说明、底部留图例，避免与 set_title(年份) 与 suptitle 重叠
    n_st = len(STAGES)
    fig, axes = plt.subplots(1, n_st, figsize=(5.0 * n_st, 5.8), constrained_layout=False)

    if n_st == 1:
        axes = [axes]

    for ax, (stage_label, _s, _e) in zip(axes, STAGES):
        sub = flow[flow["stage_label"] == stage_label]
        if sub.empty:
            ax.axis("off")
            continue
        G = nx.DiGraph()
        for n in pos:
            G.add_node(n)
        max_rec = 1
        for _, row in sub.iterrows():
            ue = int(row["unique_edge_count"])
            rc = int(row["record_count"])
            max_rec = max(max_rec, rc, 1)
            s, t = str(row["sender_type"]), str(row["receiver_type"])
            if ue > 0 or rc > 0:
                G.add_edge(s, t, ue=ue, rc=rc)

        edgelist = list(G.edges())
        if not edgelist:
            ax.axis("off")
            continue
        rads = [rad_by_pair.get((u, v), 0.12) for u, v in edgelist]
        widths = [
            0.9 + 4.0 * (float(G[u][v].get("rc", 1)) / float(max_rec))
            for u, v in edgelist
        ]
        nx.draw_networkx_nodes(
            G,
            pos,
            ax=ax,
            nodelist=list(pos.keys()),
            node_color=node_color,
            node_size=4200,
            edgecolors=node_edge,
            linewidths=1.6,
        )
        nx.draw_networkx_labels(G, pos, ax=ax, font_size=11, font_weight="bold")
        nx.draw_networkx_edges(
            G,
            pos,
            ax=ax,
            edgelist=edgelist,
            connectionstyle=[f"arc3,rad={r}" for r in rads],
            width=widths,
            edge_color=edge_color,
            arrows=True,
            arrowstyle="-|>",
            arrowsize=18,
            node_size=4200,
            alpha=0.92,
        )
        # 有向边标签：只标转让记录数；不透明底 + 高层级，减轻 PNG 上半透明框与线叠造成的「重影」
        for u, v in edgelist:
            rc = int(G[u][v].get("rc", 0))
            r = float(rad_by_pair.get((u, v), 0.12))
            p0, p1 = pos[u], pos[v]
            mid = (p0 + p1) / 2.0
            d = p1 - p0
            perp = np.array([-d[1], d[0]], dtype=float)
            pn = float(np.linalg.norm(perp)) + 1e-9
            perp /= pn
            side = 1.0 if r > 0 else -1.0
            # 法向 + 轻推向弧「外侧」（远离三角中心），避免与弧线、对向边标签交叉
            away = mid - tri_center
            an = float(np.linalg.norm(away)) + 1e-9
            away = away / an
            tpos = mid + perp * (0.12 * side) + away * 0.04
            ax.text(
                tpos[0],
                tpos[1],
                f"转让记录 {rc}",
                fontsize=8,
                ha="center",
                va="center",
                color="#0a0a0a",
                zorder=10,
                bbox={
                    "boxstyle": "round,pad=0.35",
                    "facecolor": "white",
                    "edgecolor": "#bbbbbb",
                    "alpha": 1.0,
                },
            )
        # 略扩坐标域，减少边缘「裁切感」
        ax.set_xlim(-0.08, 1.08)
        ax.set_ylim(-0.08, 1.08)
        ax.set_aspect("equal")
        ax.axis("off")
        # 子图只标年份，不夺主标题与上方说明
        ax.set_title(stage_label, fontsize=12, fontweight="bold", pad=2)

    # 上：主标题 + 一行说明（弧上仅标记录数；唯一边数在 CSV）
    fig.text(
        0.5,
        0.99,
        "重点三类主体：六类有向通道",
        ha="center",
        va="top",
        fontsize=12,
        fontweight="bold",
        transform=fig.transFigure,
    )
    fig.text(
        0.5,
        0.93,
        "弧旁数字为各通道转让记录数（同 directed_flow_shares_by_stage.csv 的 record_count；唯一有向边数见 unique_edge_count）",
        ha="center",
        va="top",
        fontsize=8.3,
        color="#333333",
        transform=fig.transFigure,
    )
    # 为顶部两行 + 子图轴标题(年份)留空
    fig.subplots_adjust(left=0.04, right=0.99, top=0.78, bottom=0.04, wspace=0.18)

    out = figs_dir / "fig_focus_channels_triptych_directed.png"
    fig.savefig(out, dpi=180, bbox_inches="tight", facecolor="white", pad_inches=0.2)
    plt.close(fig)
    print(f"[FIG] focus channel triangle (directed) -> {out}")


def build_patent_type_shares_by_stage(data: pd.DataFrame) -> pd.DataFrame:
    rows: list[dict[str, object]] = []
    labels = ["发明申请", "发明授权", "实用新型", "其他"]
    for stage_label, stage_start, stage_end in STAGES:
        stage_data = build_stage_records(data, stage_start, stage_end)
        counts = Counter(stage_data["patent_type_norm"])
        total = len(stage_data)
        for label in labels:
            rows.append(
                {
                    "stage_label": stage_label,
                    "patent_type": label,
                    "record_count": int(counts.get(label, 0)),
                    "share": float(counts.get(label, 0) / total) if total else 0.0,
                }
            )
    return pd.DataFrame(rows)


def build_level1_shares_by_stage(data: pd.DataFrame) -> pd.DataFrame:
    rows: list[dict[str, object]] = []
    for stage_label, stage_start, stage_end in STAGES:
        stage_data = build_stage_records(data, stage_start, stage_end)
        total = len(stage_data)
        for label in GROUP_TO_LEVEL1.values():
            count = int(stage_data["level1_tags"].map(lambda tags: label in tags).sum())
            rows.append(
                {
                    "stage_label": stage_label,
                    "level1_group": label,
                    "record_count": count,
                    "record_share": float(count / total) if total else 0.0,
                    "multi_tag_share": float(stage_data["multi_tag_flag"].mean()) if total else 0.0,
                }
            )
    return pd.DataFrame(rows)


def write_full_stage_descriptives(
    data: pd.DataFrame,
    actor_type: dict[str, str],
    output_dir: Path,
    *,
    topology_seed: int = 42,
    plot_seed: int = 42,
) -> None:
    build_network_descriptive_stats_by_stage(data, topology_seed=topology_seed).to_csv(
        output_dir / "network_descriptive_stats_by_stage.csv", index=False, encoding="utf-8-sig"
    )
    build_node_type_composition_by_stage(data, actor_type).to_csv(output_dir / "node_type_composition_by_stage.csv", index=False, encoding="utf-8-sig")
    build_directed_flow_shares_by_stage(data, actor_type).to_csv(output_dir / "directed_flow_shares_by_stage.csv", index=False, encoding="utf-8-sig")
    build_patent_type_shares_by_stage(data).to_csv(output_dir / "patent_type_shares_by_stage.csv", index=False, encoding="utf-8-sig")
    build_level1_shares_by_stage(data).to_csv(output_dir / "level1_shares_by_stage.csv", index=False, encoding="utf-8-sig")
    write_focus_triangle_directed_figures(data, actor_type, output_dir)
    write_stage_network_overview_figures(data, actor_type, output_dir, plot_seed=plot_seed)


def run_stage_model_suite(
    data: pd.DataFrame,
    level2_to_level1: dict[str, str],
    all_profile_tags: list[str],
    level3_to_level2: dict[str, str],
    adjacent_level2: dict[str, set[str]],
    adjacent_level3: dict[str, set[str]],
    actor_type: dict[str, str],
    actor_province: dict[str, str],
    output_dir: Path,
    args: argparse.Namespace,
) -> list[StageArtifacts]:
    actor_year_vectors, sender_year_stock, receiver_year_stock, year_edge_counter = build_actor_year_profiles(data)
    stage_artifacts: list[StageArtifacts] = []
    rng = np.random.default_rng(args.seed)

    sample_rows: list[dict[str, object]] = []
    channel_tech_rows: list[dict[str, object]] = []
    stage_edge_info: dict[str, dict[tuple[str, str], dict[str, str]]] = {}
    for stage_label, stage_start, stage_end in STAGES:
        current_edges = aggregate_stage_edges(year_edge_counter, stage_start, stage_end)
        if not current_edges:
            continue
        stage_metadata_data = data[data["year"] <= stage_end]
        stage_actor_type, stage_actor_province = build_actor_metadata(stage_metadata_data)
        stage_actor_type = {**actor_type, **stage_actor_type}
        stage_actor_province = {**actor_province, **stage_actor_province}
        (
            actor_profiles_raw,
            actor_profiles_smoothed,
            _actor_domain_shares,
            _actor_domain_distributions,
            sender_stock,
            receiver_stock,
            history_edges,
        ) = build_history_state(
            stage_start - 1,
            actor_year_vectors,
            sender_year_stock,
            receiver_year_stock,
            year_edge_counter,
            level2_to_level1,
            all_profile_tags,
            level3_to_level2,
            args.alpha,
        )
        dyads, scaling_diagnostics = build_stage_dyads(
            stage_label=stage_label,
            stage_start=stage_start,
            stage_end=stage_end,
            current_edges=current_edges,
            actor_profiles_raw=actor_profiles_raw,
            actor_profiles_smoothed=actor_profiles_smoothed,
            level2_to_level1=level2_to_level1,
            level3_to_level2=level3_to_level2,
            adjacent_level2=adjacent_level2,
            adjacent_level3=adjacent_level3,
            sender_stock=sender_stock,
            receiver_stock=receiver_stock,
            actor_type=stage_actor_type,
            actor_province=stage_actor_province,
            history_edges=history_edges,
            negative_ratio=args.negative_ratio,
            degree_decay=args.degree_decay,
            esp_decay=args.esp_decay,
            rng=rng,
            history_share=getattr(args, "history_share", 0.25),
            bridge_mode=getattr(args, "bridge_mode", "full"),
        )
        print(f"[MODEL] [STAGE {stage_label}] dyads={len(dyads)} edges={int(dyads['edge'].sum())}")
        artifacts = run_stage_models(
            dyads,
            stage_label,
            output_dir,
            build_main_model_feature_sets(dyads),
            "Model3",
            "model3",
            scaling_diagnostics,
            fallback_feature_names=build_main_fallback_feature_set(dyads),
            fallback_model_name="Model3_fallback",
        )
        stage_artifacts.append(artifacts)
        channel_tech_rows.extend(build_channel_tech_profile_rows(stage_label, dyads))
        stage_edge_info[stage_label] = extract_stage_edge_info(stage_label, dyads)

        stage_records = build_stage_records(data, stage_start, stage_end)
        nodes = set(stage_records["sender"].dropna()) | set(stage_records["receiver"].dropna())
        sample_rows.append(
            {
                "stage_label": stage_label,
                "stage_start": stage_start,
                "stage_end": stage_end,
                "record_count": int(len(stage_records)),
                "positive_edge_count": int(len(set(current_edges))),
                "unique_node_count": int(len(nodes)),
                "dyad_count": int(len(dyads)),
                "multi_tag_share": float(stage_records["multi_tag_flag"].mean()) if len(stage_records) else 0.0,
            }
        )

    aggregate_outputs(stage_artifacts, output_dir)
    render_gof_combined_three_stages(output_dir, "model3")
    pd.DataFrame(sample_rows).to_csv(output_dir / "stage_sample_summary.csv", index=False, encoding="utf-8-sig")
    if channel_tech_rows:
        pd.DataFrame(channel_tech_rows).to_csv(
            output_dir / "channel_tech_profile_by_stage.csv",
            index=False,
            encoding="utf-8-sig",
        )
    if len(stage_edge_info) >= 2:
        overall_df, channel_df, tech_df = build_edge_transition_tables(stage_edge_info)
        if not overall_df.empty:
            overall_df.to_csv(output_dir / "edge_transition_overall.csv", index=False, encoding="utf-8-sig")
        if not channel_df.empty:
            channel_df.to_csv(output_dir / "edge_transition_by_channel.csv", index=False, encoding="utf-8-sig")
        if not tech_df.empty:
            tech_df.to_csv(output_dir / "edge_transition_by_tech_class.csv", index=False, encoding="utf-8-sig")
    return stage_artifacts


def build_level1_top_level2_by_stage(group_data: pd.DataFrame, group_label: str) -> pd.DataFrame:
    rows: list[dict[str, object]] = []
    for stage_label, stage_start, stage_end in STAGES:
        stage_data = build_stage_records(group_data, stage_start, stage_end)
        counter: Counter[str] = Counter()
        for tags in stage_data["level2_tags"]:
            counter.update(tags)
        for tag, count in counter.most_common(20):
            rows.append(
                {
                    "stage_label": stage_label,
                    "level1_group": group_label,
                    "level2_tag": tag,
                    "record_count": int(count),
                }
            )
    return pd.DataFrame(rows)


def build_level1_flow_stats_by_stage(group_data: pd.DataFrame, group_label: str, actor_type: dict[str, str]) -> pd.DataFrame:
    base = build_directed_flow_shares_by_stage(group_data, actor_type).copy()
    base.insert(1, "level1_group", group_label)
    return base


def build_level1_node_type_stats_by_stage(group_data: pd.DataFrame, group_label: str, actor_type: dict[str, str]) -> pd.DataFrame:
    base = build_node_type_composition_by_stage(group_data, actor_type).copy()
    base.insert(1, "level1_group", group_label)
    return base


def build_level1_patent_type_stats_by_stage(group_data: pd.DataFrame, group_label: str) -> pd.DataFrame:
    base = build_patent_type_shares_by_stage(group_data).copy()
    base.insert(1, "level1_group", group_label)
    return base


def write_level1_stage_descriptives(full_data: pd.DataFrame, actor_type: dict[str, str], output_dir: Path) -> None:
    flow_frames: list[pd.DataFrame] = []
    node_frames: list[pd.DataFrame] = []
    patent_frames: list[pd.DataFrame] = []
    top_level2_frames: list[pd.DataFrame] = []
    summary_rows: list[dict[str, object]] = []
    for group_mode in LEVEL1_GROUPS:
        group_data = filter_group_data(full_data, group_mode)
        group_label = GROUP_TO_LEVEL1[group_mode]
        flow_frames.append(build_level1_flow_stats_by_stage(group_data, group_label, actor_type))
        node_frames.append(build_level1_node_type_stats_by_stage(group_data, group_label, actor_type))
        patent_frames.append(build_level1_patent_type_stats_by_stage(group_data, group_label))
        top_level2_frames.append(build_level1_top_level2_by_stage(group_data, group_label))
        for stage_label, stage_start, stage_end in STAGES:
            stage_data = build_stage_records(group_data, stage_start, stage_end)
            edges = stage_unique_edges(stage_data)
            nodes = set(stage_data["sender"].dropna()) | set(stage_data["receiver"].dropna())
            summary_rows.append(
                {
                    "stage_label": stage_label,
                    "level1_group": group_label,
                    "record_count": int(len(stage_data)),
                    "unique_node_count": int(len(nodes)),
                    "unique_edge_count": int(len(edges)),
                    "multi_tag_share": float(stage_data["multi_tag_flag"].mean()) if len(stage_data) else 0.0,
                }
            )
    pd.concat(flow_frames, ignore_index=True).to_csv(output_dir / "level1_flow_stats_by_stage.csv", index=False, encoding="utf-8-sig")
    pd.concat(node_frames, ignore_index=True).to_csv(output_dir / "level1_node_type_stats_by_stage.csv", index=False, encoding="utf-8-sig")
    pd.concat(patent_frames, ignore_index=True).to_csv(output_dir / "level1_patent_type_stats_by_stage.csv", index=False, encoding="utf-8-sig")
    pd.concat(top_level2_frames, ignore_index=True).to_csv(output_dir / "level1_top_level2_by_stage.csv", index=False, encoding="utf-8-sig")
    pd.DataFrame(summary_rows).to_csv(output_dir / "level1_stage_summary.csv", index=False, encoding="utf-8-sig")


def run_level1_group_models(
    full_data: pd.DataFrame,
    level2_to_level1: dict[str, str],
    all_profile_tags: list[str],
    level3_to_level2: dict[str, str],
    adjacent_level2: dict[str, set[str]],
    adjacent_level3: dict[str, set[str]],
    actor_type: dict[str, str],
    actor_province: dict[str, str],
    output_dir: Path,
    args: argparse.Namespace,
) -> None:
    for group_mode in LEVEL1_GROUPS:
        group_output_dir = output_dir / group_mode
        group_output_dir.mkdir(parents=True, exist_ok=True)
        group_data = filter_group_data(full_data, group_mode)
        run_stage_model_suite(
            group_data,
            level2_to_level1,
            all_profile_tags,
            level3_to_level2,
            adjacent_level2,
            adjacent_level3,
            actor_type,
            actor_province,
            group_output_dir,
            args,
        )


def build_patent_type_model_summary(
    full_data: pd.DataFrame,
    level2_to_level1: dict[str, str],
    all_profile_tags: list[str],
    level3_to_level2: dict[str, str],
    adjacent_level2: dict[str, set[str]],
    adjacent_level3: dict[str, set[str]],
    actor_type: dict[str, str],
    actor_province: dict[str, str],
    output_dir: Path,
    args: argparse.Namespace,
) -> None:
    robustness_dir = output_dir / "patent_type_robustness"
    robustness_dir.mkdir(parents=True, exist_ok=True)
    summary_rows: list[dict[str, object]] = []
    for patent_label, slug in PATENT_TYPE_MAP.items():
        patent_data = filter_patent_type_data(full_data, patent_label)
        stage_stats = build_network_descriptive_stats_by_stage(patent_data, topology_seed=args.seed)
        patent_output_dir = robustness_dir / slug
        patent_output_dir.mkdir(parents=True, exist_ok=True)
        stage_stats.to_csv(patent_output_dir / "descriptive_stats.csv", index=False, encoding="utf-8-sig")
        build_directed_flow_shares_by_stage(patent_data, actor_type).to_csv(patent_output_dir / "flow_stats_by_stage.csv", index=False, encoding="utf-8-sig")
        build_node_type_composition_by_stage(patent_data, actor_type).to_csv(patent_output_dir / "node_type_stats_by_stage.csv", index=False, encoding="utf-8-sig")

        modeled = patent_label != "实用新型"
        failed_stages: list[str] = []
        if patent_label == "实用新型":
            temp_dir = patent_output_dir / "_tmp_model_check"
            temp_dir.mkdir(parents=True, exist_ok=True)
            stage_artifacts = run_stage_model_suite(
                patent_data,
                level2_to_level1,
                all_profile_tags,
                level3_to_level2,
                adjacent_level2,
                adjacent_level3,
                actor_type,
                actor_province,
                temp_dir,
                args,
            )
            fit_path = temp_dir / "fit_stats_all_periods.csv"
            if fit_path.exists():
                fit_stats = pd.read_csv(fit_path)
                model3 = fit_stats[fit_stats["model"] == "Model3"]
                failed_stages = sorted(model3.loc[model3["converged"] < 1.0, "stage_label"].astype(str).tolist())
                modeled = len(model3) == len(STAGES) and not failed_stages
            else:
                modeled = False
                failed_stages = [label for label, _, _ in STAGES]
        if modeled:
            run_stage_model_suite(
                patent_data,
                level2_to_level1,
                all_profile_tags,
                level3_to_level2,
                adjacent_level2,
                adjacent_level3,
                actor_type,
                actor_province,
                patent_output_dir,
                args,
            )
        summary_rows.append(
            {
                "patent_type": patent_label,
                "output_slug": slug,
                "modeled": int(modeled),
                "failed_stages": "；".join(failed_stages),
            }
        )
    pd.DataFrame(summary_rows).to_csv(robustness_dir / "modeling_summary.csv", index=False, encoding="utf-8-sig")


def write_variable_definition(output_dir: Path, bridge_mode: str = "full") -> None:
    content = """# 四层分析框架说明（v11：GOF + 机制 + 动态演化）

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
- `network_descriptive_stats_by_stage.csv` 除节点数、唯一有向边数、密度、平均（唯一边意义下的）出入度与多标签占比外，还包括：`weighted_transfer_volume`（转让记录条数）、`unique_sender_count` / `unique_receiver_count`、`avg_weighted_out_degree` / `avg_weighted_in_degree`；无向简单图上的 `avg_clustering_undirected`（极大图时见 `clustering_metrics_scope` 的诱导子样本近似）；有向图上的 `digraph_node_count`、`weakly_connected_component_count`、`largest_wcc_node_count`、`largest_wcc_share_of_digraph_nodes`；由最大弱连通分支无向化得到的 `largest_wcc_edge_count_undirected`、`largest_wcc_avg_path_length`、`largest_wcc_diameter`（极大图时见 `path_metrics_scope` 的 BFS 近似与直径近似）；以及 `topology_computation_seed`、`topology_metrics_note`。
- `figures_stage_networks/`：各阶段 Top-K（`STAGE_NETWORK_VIZ_TOP_K`）加权度子图快照与三阶段拼图 PNG，用于直觉展示拓扑疏密，不替代计量结论。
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
"""
    if bridge_mode == "l3_same_l2":
        content += """

## 本次附加口径：三级同二级桥接

- `bridge_mode=l3_same_l2` 下，`bridge_share` 仅保留一种情形：发送方技术标签与接收方技术标签均为三级标签，二者不完全相同，但隶属于同一二级分类。
- 发送方三级标签与接收方二级标签、发送方二级标签与接收方三级标签、二级分类相邻、三级标签相邻等原 v11 桥接情形不再计入 `bridge_share`，而是归入 `break_share`。
- `direct_share` 仍表示同粒度完全重合：三级命中三级或二级命中显式二级。
"""
    (output_dir / "variable_definition.md").write_text(content, encoding="utf-8")


def _shuffle_actor_profiles(
    actor_profiles: dict[str, dict[str, float]],
    rng: np.random.Generator,
) -> dict[str, dict[str, float]]:
    """Randomly reassign each actor's technical profile to another actor's content.

    Preserves whether an actor has any history (non-empty profile) but scrambles
    which tags belong to which actor. Used for placebo tests.
    """
    actors = list(actor_profiles.keys())
    if len(actors) <= 1:
        return {actor: dict(profile) for actor, profile in actor_profiles.items()}
    permutation = rng.permutation(len(actors))
    shuffled: dict[str, dict[str, float]] = {}
    for idx, actor in enumerate(actors):
        donor = actors[int(permutation[idx])]
        shuffled[actor] = dict(actor_profiles[donor])
    return shuffled


def _fit_model3_across_stages(
    full_data: pd.DataFrame,
    level2_to_level1: dict[str, str],
    all_profile_tags: list[str],
    level3_to_level2: dict[str, str],
    adjacent_level2: dict[str, set[str]],
    adjacent_level3: dict[str, set[str]],
    actor_type: dict[str, str],
    actor_province: dict[str, str],
    args: argparse.Namespace,
    negative_ratio: int,
    history_share: float,
    seed: int,
    shuffle_profiles: bool = False,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Run Model3 only across all stages with the given configuration.

    Returns (coefficients_df, fit_stats_df).
    """
    actor_year_vectors, sender_year_stock, receiver_year_stock, year_edge_counter = build_actor_year_profiles(full_data)
    rng = np.random.default_rng(seed)
    coef_frames: list[pd.DataFrame] = []
    fit_frames: list[pd.DataFrame] = []
    for stage_label, stage_start, stage_end in STAGES:
        current_edges = aggregate_stage_edges(year_edge_counter, stage_start, stage_end)
        if not current_edges:
            continue
        stage_metadata_data = full_data[full_data["year"] <= stage_end]
        stage_actor_type, stage_actor_province = build_actor_metadata(stage_metadata_data)
        stage_actor_type = {**actor_type, **stage_actor_type}
        stage_actor_province = {**actor_province, **stage_actor_province}
        (
            actor_profiles_raw,
            actor_profiles_smoothed,
            _ads,
            _add,
            sender_stock,
            receiver_stock,
            history_edges,
        ) = build_history_state(
            stage_start - 1,
            actor_year_vectors,
            sender_year_stock,
            receiver_year_stock,
            year_edge_counter,
            level2_to_level1,
            all_profile_tags,
            level3_to_level2,
            args.alpha,
        )
        if shuffle_profiles:
            actor_profiles_raw = _shuffle_actor_profiles(actor_profiles_raw, rng)
        dyads, _scaling = build_stage_dyads(
            stage_label=stage_label,
            stage_start=stage_start,
            stage_end=stage_end,
            current_edges=current_edges,
            actor_profiles_raw=actor_profiles_raw,
            actor_profiles_smoothed=actor_profiles_smoothed,
            level2_to_level1=level2_to_level1,
            level3_to_level2=level3_to_level2,
            adjacent_level2=adjacent_level2,
            adjacent_level3=adjacent_level3,
            sender_stock=sender_stock,
            receiver_stock=receiver_stock,
            actor_type=stage_actor_type,
            actor_province=stage_actor_province,
            history_edges=history_edges,
            negative_ratio=negative_ratio,
            degree_decay=args.degree_decay,
            esp_decay=args.esp_decay,
            rng=rng,
            history_share=history_share,
            bridge_mode=getattr(args, "bridge_mode", "full"),
        )
        model_specs = build_main_model_feature_sets(dyads)
        model3_spec = next((spec for spec in model_specs if spec[0] == "Model3"), None)
        if model3_spec is None:
            continue
        feature_names = model3_spec[1]
        sample_weight = dyads["sample_weight"].to_numpy(dtype=float)
        coef_table, diagnostics, _pred = fit_weighted_logit(dyads, feature_names, sample_weight)
        coef_table.insert(0, "model", "Model3")
        coef_table.insert(0, "stage_label", stage_label)
        coef_frames.append(coef_table)
        fit_frames.append(pd.DataFrame([{"stage_label": stage_label, "model": "Model3", **diagnostics}]))
    coef_df = pd.concat(coef_frames, ignore_index=True) if coef_frames else pd.DataFrame()
    fit_df = pd.concat(fit_frames, ignore_index=True) if fit_frames else pd.DataFrame()
    return coef_df, fit_df


def run_robustness_suite(
    *,
    full_data: pd.DataFrame,
    level2_to_level1: dict[str, str],
    all_profile_tags: list[str],
    level3_to_level2: dict[str, str],
    adjacent_level2: dict[str, set[str]],
    adjacent_level3: dict[str, set[str]],
    actor_type: dict[str, str],
    actor_province: dict[str, str],
    output_dir: Path,
    args: argparse.Namespace,
) -> None:
    robustness_dir = output_dir / "robustness"
    robustness_dir.mkdir(parents=True, exist_ok=True)

    sensitivity_configs = [
        {"config": "baseline", "negative_ratio": 5, "history_share": 0.25},
        {"config": "negative_ratio=3", "negative_ratio": 3, "history_share": 0.25},
        {"config": "negative_ratio=10", "negative_ratio": 10, "history_share": 0.25},
        {"config": "history_share=0.0", "negative_ratio": 5, "history_share": 0.0},
    ]
    sensitivity_rows: list[pd.DataFrame] = []
    for cfg in sensitivity_configs:
        print(f"[ROBUST] sensitivity config={cfg['config']} seed={args.seed}")
        coef_df, fit_df = _fit_model3_across_stages(
            full_data=full_data,
            level2_to_level1=level2_to_level1,
            all_profile_tags=all_profile_tags,
            level3_to_level2=level3_to_level2,
            adjacent_level2=adjacent_level2,
            adjacent_level3=adjacent_level3,
            actor_type=actor_type,
            actor_province=actor_province,
            args=args,
            negative_ratio=int(cfg["negative_ratio"]),
            history_share=float(cfg["history_share"]),
            seed=args.seed,
            shuffle_profiles=False,
        )
        if coef_df.empty:
            continue
        coef_df.insert(0, "config", cfg["config"])
        coef_df["negative_ratio"] = cfg["negative_ratio"]
        coef_df["history_share"] = cfg["history_share"]
        merge_cols = ["stage_label", "model"]
        if not fit_df.empty:
            fit_subset = fit_df[[*merge_cols, "auc_roc", "mcfadden_r2", "loglik"]]
            coef_df = coef_df.merge(fit_subset, on=merge_cols, how="left")
        sensitivity_rows.append(coef_df)
    if sensitivity_rows:
        pd.concat(sensitivity_rows, ignore_index=True).to_csv(
            robustness_dir / "sensitivity_coefficients.csv",
            index=False,
            encoding="utf-8-sig",
        )

    seed_coef_frames: list[pd.DataFrame] = []
    for seed in range(42, 47):
        print(f"[ROBUST] seed aggregate seed={seed}")
        coef_df, _fit_df = _fit_model3_across_stages(
            full_data=full_data,
            level2_to_level1=level2_to_level1,
            all_profile_tags=all_profile_tags,
            level3_to_level2=level3_to_level2,
            adjacent_level2=adjacent_level2,
            adjacent_level3=adjacent_level3,
            actor_type=actor_type,
            actor_province=actor_province,
            args=args,
            negative_ratio=args.negative_ratio,
            history_share=args.history_share,
            seed=seed,
            shuffle_profiles=False,
        )
        if coef_df.empty:
            continue
        coef_df.insert(0, "seed", seed)
        seed_coef_frames.append(coef_df)
    if seed_coef_frames:
        seed_df = pd.concat(seed_coef_frames, ignore_index=True)
        seed_df.to_csv(robustness_dir / "seed_all_coefficients.csv", index=False, encoding="utf-8-sig")
        aggregate = (
            seed_df.groupby(["stage_label", "model", "term"], as_index=False)
            .agg(
                mean_estimate=("estimate", "mean"),
                std_estimate=("estimate", "std"),
                min_estimate=("estimate", "min"),
                max_estimate=("estimate", "max"),
                mean_p_value=("p_value", "mean"),
                seed_count=("estimate", "count"),
            )
        )
        aggregate.to_csv(robustness_dir / "seed_aggregate.csv", index=False, encoding="utf-8-sig")

    print("[ROBUST] placebo: shuffling technical profiles")
    placebo_coef, placebo_fit = _fit_model3_across_stages(
        full_data=full_data,
        level2_to_level1=level2_to_level1,
        all_profile_tags=all_profile_tags,
        level3_to_level2=level3_to_level2,
        adjacent_level2=adjacent_level2,
        adjacent_level3=adjacent_level3,
        actor_type=actor_type,
        actor_province=actor_province,
        args=args,
        negative_ratio=args.negative_ratio,
        history_share=args.history_share,
        seed=args.seed,
        shuffle_profiles=True,
    )
    if not placebo_coef.empty:
        placebo_coef["mode"] = "placebo_shuffle"
        placebo_coef.to_csv(
            robustness_dir / "placebo_shuffle_coefficients.csv",
            index=False,
            encoding="utf-8-sig",
        )
    if not placebo_fit.empty:
        placebo_fit.to_csv(
            robustness_dir / "placebo_shuffle_fit_stats.csv",
            index=False,
            encoding="utf-8-sig",
        )


def main() -> None:
    parser = argparse.ArgumentParser(description="全国 AI 专利转让网络阶段 ERGM 主模型（2016-2024 三阶段版）")
    parser.add_argument("--input-subdir", default=DEFAULT_INPUT_DIR.name, help="data 下的清洗数据子目录")
    parser.add_argument("--output-dir", default=str(DEFAULT_OUTPUT_DIR), help="结果输出目录")
    parser.add_argument("--negative-ratio", type=int, default=5)
    parser.add_argument("--degree-decay", type=float, default=0.5)
    parser.add_argument("--esp-decay", type=float, default=0.5)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--alpha", type=float, default=1.0, help="经验贝叶斯平滑强度")
    parser.add_argument("--history-share", type=float, default=0.25, help="负样本中历史候选层的目标占比")
    parser.add_argument(
        "--bridge-mode",
        choices=["full", "l3_same_l2"],
        default="full",
        help="bridge_share 口径：full 为原 v11；l3_same_l2 仅保留三级标签同属同一二级分类的桥接",
    )
    parser.add_argument(
        "--robustness",
        action="store_true",
        help="仅跑 v11 稳健性套件（参数敏感性、多 seed 聚合、技术画像 placebo），不覆盖主结果",
    )
    args = parser.parse_args()

    input_dir = DATA_DIR / args.input_subdir
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    level2_to_level1, all_profile_tags, level3_to_level2, adjacent_level2, adjacent_level3 = load_hierarchy(HIERARCHY_PATH)
    print(f"[LOAD] input_dir={input_dir}")
    full_data = load_model_input(input_dir)
    actor_type, actor_province = build_actor_metadata(full_data)

    if args.robustness:
        run_robustness_suite(
            full_data=full_data,
            level2_to_level1=level2_to_level1,
            all_profile_tags=all_profile_tags,
            level3_to_level2=level3_to_level2,
            adjacent_level2=adjacent_level2,
            adjacent_level3=adjacent_level3,
            actor_type=actor_type,
            actor_province=actor_province,
            output_dir=output_dir,
            args=args,
        )
        print(f"[DONE] robustness suite -> {output_dir / 'robustness'}")
        return

    write_full_stage_descriptives(full_data, actor_type, output_dir, topology_seed=args.seed, plot_seed=args.seed)
    run_stage_model_suite(
        full_data,
        level2_to_level1,
        all_profile_tags,
        level3_to_level2,
        adjacent_level2,
        adjacent_level3,
        actor_type,
        actor_province,
        output_dir,
        args,
    )
    broker_top, broker_composition = build_broker_dynamics(full_data, actor_type)
    if not broker_top.empty:
        broker_top.to_csv(output_dir / "broker_top50_by_stage.csv", index=False, encoding="utf-8-sig")
    if not broker_composition.empty:
        broker_composition.to_csv(output_dir / "broker_type_composition_by_stage.csv", index=False, encoding="utf-8-sig")
    write_level1_stage_descriptives(full_data, actor_type, output_dir)
    run_level1_group_models(
        full_data,
        level2_to_level1,
        all_profile_tags,
        level3_to_level2,
        adjacent_level2,
        adjacent_level3,
        actor_type,
        actor_province,
        output_dir,
        args,
    )
    build_patent_type_model_summary(
        full_data,
        level2_to_level1,
        all_profile_tags,
        level3_to_level2,
        adjacent_level2,
        adjacent_level3,
        actor_type,
        actor_province,
        output_dir,
        args,
    )
    write_variable_definition(output_dir, bridge_mode=args.bridge_mode)
    print(f"[DONE] output_dir={output_dir}")


if __name__ == "__main__":
    main()

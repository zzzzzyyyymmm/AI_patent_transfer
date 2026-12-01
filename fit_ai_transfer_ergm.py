"""Revision-1: sampled weighted ERGM pseudolikelihood, directed OTP changes.
No network-dependence-adjusted inference or joint-network simulation is claimed.
"""
from __future__ import annotations
import argparse
import json
import math
from collections import Counter, defaultdict
from functools import lru_cache
from pathlib import Path
import numpy as np
import pandas as pd
from scipy.special import expit
from scipy.optimize import minimize, linprog
from revision_common import SCHEMA, VERSION, actor, text, digest, require_empty, save_manifest
ROOT = Path(__file__).resolve().parent
STAGES = [
    ("2016-2018", 2016, 2018),
    ("2019-2021", 2019, 2021),
    ("2022-2024", 2022, 2024),
]

GROUP_TO_LEVEL1 = {
    "hardware_platform": "硬件平台",
    "key_technology": "关键技术",
    "general_technology": "通用技术",
}

FOCUS_TYPES = ("企业", "学校", "科研单位")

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

def normalize_text(value: object) -> str:
    if value is None:
        return ""
    if isinstance(value, float) and pd.isna(value):
        return ""
    return str(value).replace("\u3000", " ").replace("\xa0", " ").strip()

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

def map_raw_type(raw_type: object) -> str:
    text = normalize_text(raw_type)
    if not text:
        return "其他"
    hits = {label for label, patterns in TYPE_PATTERNS.items() if any(pattern in text for pattern in patterns)}
    if len(hits) == 1:
        return next(iter(hits))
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

def load_hierarchy(path):
    df = pd.read_excel(path)
    required = {'一级分类','二级分类','三级分类','IPC分类号','关键词'}
    if required - set(df):
        raise ValueError(f'分类表缺列 {required-set(df)}')
    df[['一级分类','二级分类']] = df[['一级分类','二级分类']].ffill()
    l2, l3 = {}, {}
    for row in df.to_dict('records'):
        one, two, three = (text(row[x]) for x in ['一级分类','二级分类','三级分类'])
        if not one or not two:
            raise ValueError('分类层级缺失')
        if two in l2 and l2[two] != one:
            raise ValueError(f'二级名称多重父类：{two}，需改用唯一分类编码')
        l2[two] = one
        if three and three != '无':
            if three in l3 and l3[three] != two:
                raise ValueError(f'三级名称多重父类：{three}，需改用唯一分类编码')
            l3[three] = two
    return l2, l3


def load_model_input(input_dir, hierarchy_path):
    manifest = input_dir / 'cleaning_manifest.json'
    m = json.loads(manifest.read_text(encoding='utf-8'))
    if m.get('schema') != SCHEMA or any(m.get('scripts', {}).get(name) != digest(ROOT/name) for name in ['clean_ai_patent_transfer.py','revision_common.py']):
        raise ValueError('清洗版本不匹配，请使用本包重新清洗')
    if digest(hierarchy_path) not in m['inputs'].values():
        raise ValueError('分类表与清洗时不一致')
    frames = []
    for path in sorted(input_dir.glob('ai_patent_transfer_*.csv')):
        if m.get('outputs', {}).get(path.name) != digest(path):
            raise ValueError(f'清洗输出被修改或不属于该运行：{path}')
        frames.append(pd.read_csv(path, dtype=str).fillna(''))
    if not frames:
        raise ValueError('没有年度清洗 CSV')
    d = pd.concat(frames, ignore_index=True)
    if d['event_id'].duplicated().any():
        raise ValueError('跨文件重复事件，禁止继续')
    l2, l3 = load_hierarchy(hierarchy_path)
    d['year'] = d['转让生效年份'].astype(int)
    d['application_id'] = d['申请号'].map(actor)
    d['sender'], d['receiver'] = d['转让人'].map(actor), d['受让人'].map(actor)
    if ((d['sender'] == '') | (d['receiver'] == '') | (d['sender'] == d['receiver'])).any():
        raise ValueError('无效主体或自环')
    d['sender_type_raw'], d['receiver_type_raw'] = d['转让人类型'], d['受让人类型']
    d['sender_province_obs'] = d.get('转让人地址', pd.Series('', index=d.index)).map(extract_province)
    d['receiver_province_obs'] = d['受让人地址'].map(extract_province)
    weights, ones = [], []
    for paths_json in d['AI分类路径json']:
        paths = json.loads(paths_json)
        tags, domains = set(), set()
        for one, two, three in paths:
            if l2.get(two) != one or (three and l3.get(three) != two):
                raise ValueError(f'标签路径与分类表不一致：{[one,two,three]}')
            tags.add(f'L3::{three}' if three else f'L2::{two}')
            domains.add(one)
        weights.append(equal_weight_mapping(sorted(tags)))
        ones.append(sorted(domains))
    d['tag_weights_finest'] = weights
    d['level1_tags'] = ones
    d['patent_types'] = d['专利类型集合json'].map(json.loads)
    return d


def build_actor_year_profiles(data):
    """Unique actor-application-year, union tags before equal weighting.

    Activity = unique applications in each role/year, summed over the window.
    This intentionally does not label activity as number of transfer events.
    """
    merged = defaultdict(set)
    sender_apps, receiver_apps = defaultdict(set), defaultdict(set)
    edges = defaultdict(Counter)
    for r in data.itertuples(index=False):
        edges[r.year][r.sender, r.receiver] += 1
        sender_apps[r.year, r.sender].add(r.application_id)
        receiver_apps[r.year, r.receiver].add(r.application_id)
        for a in {r.sender, r.receiver}:
            merged[r.year, a, r.application_id].update(r.tag_weights_finest)
    vectors = defaultdict(lambda: defaultdict(Counter))
    for (year,a,app), tags in sorted(merged.items()):
        vectors[year][a].update(equal_weight_mapping(sorted(tags)))
    return vectors, sender_apps, receiver_apps, edges


def history_state(profile_data, start):
    before = profile_data[profile_data['year'].between(start-5, start-1)]
    vectors, send_apps, recv_apps, edges = build_actor_year_profiles(before)
    profiles, stock_out, stock_in, history = defaultdict(Counter), Counter(), Counter(), Counter()
    for year in sorted(vectors):
        for a, vector in vectors[year].items():
            profiles[a].update(vector)
    for (year,a), apps in send_apps.items(): stock_out[a] += len(apps)
    for (year,a), apps in recv_apps.items(): stock_in[a] += len(apps)
    for values in edges.values(): history.update(values)
    return dict(profiles), {a:math.log1p(v) for a,v in stock_out.items()}, {a:math.log1p(v) for a,v in stock_in.items()}, history


def stage_actor_types(data, start, end):
    """One actor type per stage, pooling both roles; unique patent votes.

    Only current-stage observations are used. Conflicts have no arbitrary
    tie-break: the unique maximum wins, tied maxima are unknown.
    """
    votes=defaultdict(set)
    raw_labels=defaultdict(set)
    actors=set()
    current=data[data['year'].between(start,end)]
    for r in current.itertuples(index=False):
        for a,raw in [(r.sender,r.sender_type_raw),(r.receiver,r.receiver_type_raw)]:
            actors.add(a)
            if text(raw):
                label=map_raw_type(raw)
                votes[a].add((r.application_id,label))
                raw_labels[a].add(text(raw))
    mapping={};audit=[]
    for a in sorted(actors):
        counts=Counter(label for app,label in votes[a])
        winners=sorted(k for k,v in counts.items() if v==max(counts.values())) if counts else []
        chosen=winners[0] if len(winners)==1 else '未知'
        reason=('single_class' if len(counts)==1 else 'unique_majority') if len(winners)==1 else ('tie' if counts else 'no_label')
        mapping[a]=chosen
        audit.append(dict(actor=a,actor_type=chosen,assignment=reason,class_conflict=len(counts)>1,
                          class_count=len(counts),unique_patent_class_votes=len(votes[a]),
                          votes_json=json.dumps(dict(sorted(counts.items())),ensure_ascii=False),
                          raw_labels_json=json.dumps(sorted(raw_labels[a]),ensure_ascii=False)))
    return mapping,pd.DataFrame(audit,columns=['actor','actor_type','assignment','class_conflict','class_count','unique_patent_class_votes','votes_json','raw_labels_json'])


def historical_provinces(data, start):
    provinces=defaultdict(Counter)
    for r in data[data['year']<start].itertuples(index=False):
        for a,province in [(r.sender,r.sender_province_obs),(r.receiver,r.receiver_province_obs)]:
            if province:provinces[a][province]+=1
    result={}
    for a,counts in provinces.items():
        winners=sorted(k for k,v in counts.items() if v==max(counts.values()))
        result[a]=winners[0] if len(winners)==1 else ''
    return result


def risk_nodes(data, start, end, args):
    if args.risk_set == 'observed':
        subset = data[data['year'].between(start,end)]
        return sorted(set(subset['sender']) | set(subset['receiver']))
    if args.risk_set == 'history':
        subset = data[data['year'].between(start-5,start-1)]
        return sorted(set(subset['sender']) | set(subset['receiver']))
    registry = args.registry_data
    return sorted(registry.loc[registry['stage_start'] == start,'actor'])


def make_gwesp_change(edges, decay):
    if not 0 <= decay <= 20: raise ValueError('decay 必须在 [0,20]')
    edges = set(edges)
    out, inc = defaultdict(set), defaultdict(set)
    for a,b in edges:
        if a == b: raise ValueError('GWESP 不允许自环')
        out[a].add(b); inc[b].add(a)
    q = -math.expm1(-decay)
    @lru_cache(maxsize=200000)
    def esp(a,b): return len(out[a] & inc[b])
    def change(i,j):
        if i == j: raise ValueError('不允许自环')
        present = (i,j) in edges
        def base_esp(a,b):
            count = esp(a,b)
            if present:
                count -= int(a == i and j in inc[b])
                count -= int(b == j and i in out[a])
            return count
        s = base_esp(i,j)
        # f(s)=exp(decay)*(1-q**s), plus affected existing edges.
        result = math.exp(decay) * (1-q**s)
        for k in (out[i] & out[j]) - {i,j}:
            result += q ** base_esp(i,k)
        for k in (inc[i] & inc[j]) - {i,j}:
            result += q ** base_esp(k,j)
        return result
    return change


def sample_negative_dyads(nodes, positive, history, sample_size, rng, history_share=.25):
    nodes = sorted(set(nodes)); universe = len(nodes)*(len(nodes)-1)
    node_set = set(nodes)
    positive = set(positive)
    if any(a == b or a not in node_set or b not in node_set for a,b in positive):
        raise ValueError('正边不属于风险集')
    if not 0 <= history_share <= 1: raise ValueError('history_share 应在 [0,1]')
    available = universe-len(positive)
    target = min(int(sample_size),available)
    if target < 0: raise ValueError('负样本数不能为负')
    if available and target == 0: raise ValueError('非空负样本总体不能抽零条')
    H = {e for e in history if e[0] in node_set and e[1] in node_set and e[0] != e[1] and e not in positive}
    # share=0 means one uniform stratum over ALL negatives, including history.
    stratified = bool(H) and history_share > 0
    hsize = len(H) if stratified else 0
    rsize = available-hsize
    nonempty = int(hsize>0)+int(rsize>0)
    if target < nonempty: raise ValueError('抽样预算小于非空层数，无法保证正包含概率')
    nh = min(hsize, max(int(target*history_share),1)) if hsize else 0
    if rsize:
        nh = min(nh,target-1)
    nr = min(target-nh,rsize)
    nh = min(hsize,target-nr)
    chosen_h = []
    if nh:
        candidates = sorted(H)
        chosen_h = [candidates[int(k)] for k in np.atleast_1d(rng.choice(hsize, size=nh, replace=False))]
    forbidden = positive | (H if stratified else set())
    if nr == rsize and nr > 0 or (universe <= 2000000 and nr > rsize//4):
        candidates = [(a,b) for a in nodes for b in nodes if a != b and (a,b) not in forbidden]
        chosen_r = [candidates[int(k)] for k in np.atleast_1d(rng.choice(len(candidates),size=nr,replace=False))]
    else:
        chosen = set(); draws = 0
        # Uniform rejection sampling; fail rather than silently truncate.
        cap = max(100000,nr*1000)
        while len(chosen) < nr:
            batch = min(max(1000,2*(nr-len(chosen))),100000)
            if draws+batch > cap: raise RuntimeError('拒绝抽样过慢，降低抽样比例或采用较小风险集')
            flat = rng.integers(0,universe,size=batch); draws += batch
            for index in flat:
                a, offset = divmod(int(index),len(nodes)-1)
                b = offset + int(offset >= a)
                e = (nodes[a],nodes[b])
                if e not in forbidden: chosen.add(e)
                if len(chosen) == nr: break
        chosen_r = sorted(chosen)
    rows, summary = [], []
    for label, selected, size in [('history',chosen_h,hsize),('remaining' if stratified else 'all_negative',chosen_r,rsize)]:
        if size:
            if not selected: raise RuntimeError('非空层未抽样')
            pi = len(selected)/size
            rows.extend((e,1/pi,label,pi) for e in selected)
            summary.append(dict(stratum=label,population_size=size,sample_count=len(selected),inclusion_probability=pi,weight=1/pi))
    if not math.isclose(sum(r[1] for r in rows),available, rel_tol=1e-10,abs_tol=1e-8):
        raise AssertionError('负样本权重总和校验失败')
    return sorted(rows), summary


def weighted_standardize(values, weights, parameters=None):
    x, w = np.asarray(values,float), np.asarray(weights,float)
    if not len(x) or not np.isfinite(x).all() or not np.isfinite(w).all() or (w<=0).any():
        raise ValueError('标准化输入无效')
    if parameters is None:
        lo, hi = weighted_quantile(x,w,.01), weighted_quantile(x,w,.99)
        enabled = hi > lo
        clipped = np.clip(x,lo,hi) if enabled else x
        mean = float(np.average(clipped,weights=w))
        sd = float(np.sqrt(np.average((clipped-mean)**2,weights=w)))
        parameters = dict(lower=lo,upper=hi,winsorized=bool(enabled),mean=mean,std=sd,zero_variance=sd<=1e-12)
    clipped = np.clip(x,parameters['lower'],parameters['upper']) if parameters['winsorized'] else x
    z = (clipped-parameters['mean'])/parameters['std'] if not parameters['zero_variance'] else np.zeros(len(x))
    return z, parameters


def build_stage_dyads(data, profile_data, l2, l3, label, start, end, args, rng, scaling=None, shuffle=False):
    nodes = risk_nodes(args.universe_data,start,end,args)
    if len(nodes) < 2: raise ValueError(f'{label}: 风险节点不足2个')
    node_set = set(nodes)
    observed = data[data['year'].between(start,end)]
    original_positive = set(zip(observed['sender'],observed['receiver']))
    positive = {e for e in original_positive if e[0] in node_set and e[1] in node_set}
    if not positive: raise ValueError(f'{label}: 风险集内无正边')
    negatives, sample_summary = sample_negative_dyads(nodes,positive,history_state(profile_data,start)[3],
                max(1,int(len(positive)*args.negative_ratio)),rng,args.history_share)
    profiles, out_stock, in_stock, history = history_state(profile_data,start)
    if shuffle:
        actors = sorted(a for a,p in profiles.items() if p)
        perm = rng.permutation(actors)
        profiles = {**profiles,**{a:profiles[b] for a,b in zip(actors,perm)}}
    types,type_audit = stage_actor_types(args.universe_data,start,end)
    provinces = historical_provinces(args.universe_data,start)
    if args.risk_set == 'external':
        reg = args.registry_data[args.registry_data['stage_start'] == start]
        for r in reg.to_dict('records'):
            if r['actor'] not in types and text(r.get('actor_type')): types[r['actor']] = map_raw_type(r['actor_type'])
            if text(r.get('province')): provinces[r['actor']] = extract_province(r['province'])
    gwesp = make_gwesp_change(positive,args.esp_decay)
    outdegree, indegree = Counter(a for a,b in positive), Counter(b for a,b in positive)
    rows = []
    candidates = [(e,1.,'positive',1.,1) for e in sorted(positive)] + [(e,w,s,pi,0) for e,w,s,pi in negatives]
    q = -math.expm1(-args.degree_decay)
    for (a,b),weight,stratum,pi,y in candidates:
        pa,pb = profiles.get(a,{}),profiles.get(b,{})
        direct,bridge,broken = classify_sender_receiver_bridge(pa,pb,l2,l3,{}, {},bridge_mode='l3_same_l2')
        ta,tb = types.get(a,'未知'),types.get(b,'未知')
        ga,gb = provinces.get(a,''),provinces.get(b,'')
        row = dict(stage_label=label,sender=a,receiver=b,edge=y,sample_weight=weight,stratum=stratum,inclusion_probability=pi,
                   main_type_sender=ta,main_type_receiver=tb,
                   edges_term=1.,gwesp_term=gwesp(a,b),gwidegree_term=q**(indegree[b]-y),gwodegree_term=q**(outdegree[a]-y),
                   direct_share_raw=direct,bridge_share_raw=bridge,break_share_raw=broken,
                   sender_has_history=float(bool(pa)),receiver_has_history=float(bool(pb)),geo_prox=float(bool(ga and ga==gb)),
                   geo_known=float(bool(ga and gb)),sender_type_missing=float(ta=='未知'),receiver_type_missing=float(tb=='未知'),
                   out_stock5_sender=out_stock.get(a,0.),in_stock5_receiver=in_stock.get(b,0.))
        for one,two in DIRECTED_CHANNELS: row[f'channel__{one}__{two}'] = float(ta==one and tb==two)
        rows.append(row)
    d = pd.DataFrame(rows)
    params = {}
    for variable in ['direct','bridge','break']:
        key = f'{variable}_share'
        d[key+'_std'],params[key] = weighted_standardize(d[key+'_raw'],d['sample_weight'],None if scaling is None else scaling[key])
    for one,two in DIRECTED_CHANNELS:
        channel = f'channel__{one}__{two}'
        for variable in ['direct','bridge']: d[f'{channel}__x__{variable}_share_std'] = d[channel]*d[f'{variable}_share_std']
    summary = dict(stage_label=label,stage_start=start,stage_end=end,risk_set=args.risk_set,node_count=len(nodes),
                   possible_dyads=len(nodes)*(len(nodes)-1),positive_edge_count=len(positive),
                   excluded_positive_edge_count=len(original_positive-positive),sampled_negative_count=len(negatives),
                   sum_sample_weight=float(d['sample_weight'].sum()),strata=sample_summary)
    period = args.current_output / f'period_{label.replace("-","_")}'
    period.mkdir(parents=True,exist_ok=True)
    pd.DataFrame({'actor':nodes,'actor_type':[types.get(a,'未知') for a in nodes],
                  'province':[provinces.get(a,'') for a in nodes]}).to_csv(period/'risk_nodes.csv',index=False,encoding='utf-8-sig')
    type_audit.to_csv(period/'actor_type_audit.csv',index=False,encoding='utf-8-sig')
    type_audit[type_audit['class_conflict']].to_csv(period/'actor_type_conflicts.csv',index=False,encoding='utf-8-sig')
    write_network_description(nodes,positive,period)
    return d,params,summary


def write_network_description(nodes,edges,period):
    import networkx as nx
    graph = nx.DiGraph(); graph.add_nodes_from(nodes); graph.add_edges_from(edges)
    components = sorted((len(c) for c in nx.weakly_connected_components(graph)),reverse=True)
    pd.DataFrame([dict(node_count=len(nodes),edge_count=len(edges),density=nx.density(graph),
                       weak_component_count=len(components),largest_wcc_node_count=components[0],
                       largest_wcc_share=components[0]/len(nodes),reciprocity=nx.reciprocity(graph))]).to_csv(period/'network_description.csv',index=False)
    for name,degree in [('in_degree',graph.in_degree()),('out_degree',graph.out_degree())]:
        pd.DataFrame(sorted(Counter(v for a,v in degree).items()),columns=['degree','node_count']).to_csv(period/f'{name}_distribution.csv',index=False)
    pd.DataFrame(sorted(edges),columns=['sender','receiver']).to_csv(period/'positive_edges.csv',index=False,encoding='utf-8-sig')


def feature_sets():
    base = ['edges_term','gwesp_term','gwidegree_term','gwodegree_term']
    channels = [f'channel__{a}__{b}' for a,b in DIRECTED_CHANNELS]
    controls = ['geo_prox','geo_known','out_stock5_sender','in_stock5_receiver','sender_has_history','receiver_has_history','sender_type_missing','receiver_type_missing']
    tech = ['direct_share_std','bridge_share_std']
    return [('Model0',base),('Model1',base+channels),('Model2',base+channels+controls),('Model3',base+channels+controls+tech),
            ('Model4',base+channels+controls+tech+[f'{c}__x__{t}' for c in channels for t in tech])]


def fit_weighted_logit(d,features):
    """Weighted MPLE point estimates; inferential SE/p-values deliberately unset."""
    X,y,w = d[features].to_numpy(float),d['edge'].to_numpy(float),d['sample_weight'].to_numpy(float)
    if not np.isfinite(X).all() or not np.isfinite(w).all() or (w<=0).any() or len(set(y)) != 2:
        raise ValueError('模型输入非有限、权重无效或结果变量只有一类')
    # Preserve feature order; mark constant/aliased terms rather than use hidden ridge.
    keep = []
    for j in range(X.shape[1]):
        candidate = X[:,keep+[j]] * np.sqrt(w/w.sum())[:,None]
        norms = np.linalg.norm(candidate,axis=0)
        if norms[-1] <= 1e-12: continue
        if np.linalg.matrix_rank(candidate/np.maximum(norms,1e-12),tol=1e-10) > len(keep): keep.append(j)
    separation_terms=[]
    # A nonconstant binary indicator observed in only one outcome class implies
    # an unbounded unpenalized coefficient, even with a small optimizer gradient.
    for j in keep:
        values=X[:,j]
        unique=np.unique(values)
        if len(unique)==2 and np.array_equal(unique,np.array([0.,1.])):
            for level in [0.,1.]:
                mask=values==level
                if mask.any() and len(np.unique(y[mask]))==1:
                    separation_terms.append(dict(term=features[j],level=level,outcome=int(y[mask][0]),count=int(mask.sum())))
    lp_status='not_run_single_binary_separation' if separation_terms else 'not_run'
    lp_gain=np.nan;lp_min_margin=np.nan;lp_strict_count=0
    separation_check_completed=bool(separation_terms)
    if not separation_terms:
        # With all weights positive, separation is a property of the design,
        # not of the common weight scale. Check quasi/complete directions jointly.
        signed=(2*y-1)[:,None]*X[:,keep]
        signed/=np.maximum(np.max(np.abs(signed),axis=0),1.)
        lp=linprog(-signed.mean(axis=0),A_ub=-signed,b_ub=np.zeros(len(y)),
                   bounds=[(-1.,1.)]*len(keep),method='highs',
                   options={'time_limit':45.,'primal_feasibility_tolerance':1e-8,'dual_feasibility_tolerance':1e-8})
        lp_status=str(lp.message)
        separation_check_completed=bool(lp.success)
        if lp.success:
            margins=signed@lp.x
            lp_gain=float(margins.mean());lp_min_margin=float(margins.min())
            lp_strict_count=int((margins>1e-7).sum())
            if lp_gain>1e-8 and lp_min_margin>=-1e-7 and lp_strict_count:
                separation_terms.append(dict(method='linear_program',term='linear_combination',
                    positive_margin_rows=lp_strict_count,min_margin=lp_min_margin,
                    direction={features[keep[j]]:float(v) for j,v in enumerate(lp.x) if abs(v)>1e-7}))
    Z = X[:,keep]; scale = np.sqrt(np.average(Z**2,axis=0,weights=w)); scale[scale==0] = 1
    Zs = Z/scale; wn = w/w.sum()
    def loss(b):
        eta = Zs@b
        return float(np.sum(wn*(np.logaddexp(0,eta)-y*eta)))
    def jac(b): return Zs.T@(wn*(expit(Zs@b)-y))
    result = minimize(loss,np.zeros(len(keep)),jac=jac,method='BFGS',options={'gtol':1e-8,'maxiter':1000})
    newton_steps=0
    # BFGS absolute gradient stopping can be too loose for rare, weighted cells.
    # Refine the SAME unpenalized objective, with exact Hessian and line search.
    if not separation_terms:
        for _ in range(12):
            eta=Zs@result.x
            probability=expit(eta)
            grad=Zs.T@(wn*(probability-y))
            hess_refine=Zs.T@((wn*probability*(1-probability))[:,None]*Zs)
            if np.max(np.abs(grad))<1e-12 or np.max(np.abs(eta))>=30 or np.linalg.cond(hess_refine)>=1e10:break
            try: step=np.linalg.solve(hess_refine,grad)
            except np.linalg.LinAlgError:break
            old=loss(result.x);factor=1.
            while factor>=2**-20:
                candidate=result.x-factor*step
                if loss(candidate)<=old+1e-15:
                    result.x=candidate;newton_steps+=1;break
                factor/=2
            if factor<2**-20:break
    beta = result.x/scale; mu = expit(Z@beta)
    hess = Zs.T@((wn*mu*(1-mu))[:,None]*Zs)
    gradient = float(np.max(np.abs(jac(result.x))))
    cond = float(np.linalg.cond(hess))
    extreme = float(np.max(np.abs(Z@beta)))
    usable = gradient < 1e-6 and np.isfinite(beta).all() and cond < 1e12 and extreme < 30 and not separation_terms and separation_check_completed
    coefficients = []
    for j,name in enumerate(features):
        coefficients.append(dict(term=name,estimate=float(beta[keep.index(j)]) if j in keep and usable else np.nan,
                                 optimizer_estimate=float(beta[keep.index(j)]) if j in keep else np.nan,
                                 std_error=np.nan,p_value=np.nan,
                                 status=('estimated' if usable else ('separated' if separation_terms else 'unstable')) if j in keep else 'not_estimable',
                                 inference='not_available_network_dependence'))
    logpl = -loss(result.x)*w.sum()
    p0 = np.average(y,weights=w)
    nullpl = w.sum()*(p0*math.log(p0)+(1-p0)*math.log1p(-p0))
    stats = dict(estimator='sampled_weighted_MPLE',converged=bool(usable),optimizer_success=bool(result.success),
                 optimizer_message=str(result.message),iterations=int(result.nit)+newton_steps,newton_refinement_steps=newton_steps,max_scaled_gradient=gradient,
                 scaled_hessian_condition_number=cond,max_abs_eta=extreme,num_params=len(keep),
                 total_weight=float(w.sum()),max_weight=float(w.max()),kish_effective_sample_size=float(w.sum()**2/(w@w)),
                 weighted_log_pseudolikelihood=logpl,mcfadden_pseudo_r2=1-logpl/nullpl,
                 auc_roc_in_sample=weighted_auc(y,mu,w),brier_in_sample=float(np.average((y-mu)**2,weights=w)),
                 inference_status='unavailable',network_gof_status='not_run',
                 separation_check_completed=separation_check_completed,separation_lp_status=lp_status,
                 separation_lp_mean_margin=lp_gain,separation_lp_min_margin=lp_min_margin,separation_lp_positive_rows=lp_strict_count,
                 separation_detected=bool(separation_terms),separation_terms=json.dumps(separation_terms,ensure_ascii=False))
    prediction = d[['sender','receiver','edge','sample_weight','stratum','inclusion_probability']].copy()
    prediction['fitted_probability'] = mu
    prediction['valid_for_interpretation'] = bool(usable)
    return pd.DataFrame(coefficients),stats,prediction


def probability_changes(d,coef,params):
    """+0.1 transfer of break share to direct OR bridge for eligible dyads."""
    coef = coef[coef['status']=='estimated']
    if coef.empty: return pd.DataFrame(columns=['variable','raw_change','eligible_weight','eligible_sample_count','average_conditional_probability_change','interpretation'])
    terms = list(coef['term']); beta = coef['estimate'].to_numpy(float)
    mu = expit(d[terms].to_numpy(float)@beta)
    both = (d['sender_has_history']==1)&(d['receiver_has_history']==1)
    eligible = both & (d['break_share_raw'] >= .1-1e-12)
    rows = []
    for var in ['direct','bridge']:
        changed = d.copy(); raw = f'{var}_share_raw'
        changed[raw] = np.minimum(1.,changed[raw]+.1)
        changed['break_share_raw'] = np.maximum(0,changed['break_share_raw']-.1)
        for name in ['direct','bridge','break']:
            changed[f'{name}_share_std'],_ = weighted_standardize(changed[f'{name}_share_raw'],changed['sample_weight'],params[f'{name}_share'])
        for one,two in DIRECTED_CHANNELS:
            channel = f'channel__{one}__{two}'
            for name in ['direct','bridge']: changed[f'{channel}__x__{name}_share_std'] = changed[channel]*changed[f'{name}_share_std']
        delta = expit(changed[terms].to_numpy(float)@beta)-mu
        rows.append(dict(variable=var,raw_change=.1,eligible_weight=float(d.loc[eligible,'sample_weight'].sum()),
                         eligible_sample_count=int(eligible.sum()),
                         average_conditional_probability_change=float(np.average(delta[eligible],weights=d.loc[eligible,'sample_weight'])) if eligible.any() else np.nan,
                         interpretation='break_to_target_share; eligible history dyads; fixed other network ties; no causal interpretation'))
    return pd.DataFrame(rows, columns=['variable','raw_change','eligible_weight','eligible_sample_count','average_conditional_probability_change','interpretation'])


def run_suite(data,profile_data,l2,l3,args,out,scaling_reference=None,only_model3=False,shuffle=False,allow_empty=False):
    out.mkdir(parents=True,exist_ok=True); args.current_output = out
    coefficients, fits, samples, scales, skipped = [],[],[],{},[]
    for label,start,end in args.stages:
        available = set(args.universe_data['year'])
        if not set(range(start-5,start)).issubset(args.loaded_years):
            raise ValueError(f'{label}: 缺少完整五年历史输入文件')
        subset=data[data['year'].between(start,end)]
        allowed=set(risk_nodes(args.universe_data,start,end,args))
        if allow_empty and not any(a in allowed and b in allowed for a,b in zip(subset['sender'],subset['receiver'])):
            skipped.append(dict(stage_label=label,reason='no_positive_edges_in_risk_set'))
            continue
        d,params,summary = build_stage_dyads(data,profile_data,l2,l3,label,start,end,args,
                 np.random.default_rng(args.seed+start), None if scaling_reference is None else scaling_reference[label],shuffle)
        period = out/f'period_{label.replace("-","_")}'
        d.to_csv(period/'dyads.csv',index=False,encoding='utf-8-sig')
        (period/'scaling.json').write_text(json.dumps(params,ensure_ascii=False,indent=2),encoding='utf-8')
        samples.append(summary); scales[label]=params
        stage_coefs,stage_fits = [],[]
        specs = [s for s in feature_sets() if (s[0]=='Model3' if only_model3 else (args.interactions or s[0]!='Model4'))]
        for model,terms in specs:
            print(f'[MODEL] {label} {model}',flush=True)
            coef,stats,pred = fit_weighted_logit(d,terms)
            print(f'[DIAGNOSTIC] {label} {model}: numerically_usable={stats["converged"]}, separation={stats["separation_detected"]}, check_completed={stats["separation_check_completed"]}',flush=True)
            coef.insert(0,'model',model); coef.insert(0,'stage_label',label)
            stage_coefs.append(coef); stage_fits.append(dict(stage_label=label,model=model,**stats))
            pred.to_csv(period/f'predictions_{model.lower()}.csv',index=False,encoding='utf-8-sig')
            if model == 'Model3':
                probability_changes(d,coef,params).to_csv(period/'conditional_probability_changes.csv',index=False,encoding='utf-8-sig')
        pd.concat(stage_coefs).to_csv(period/'coefficients.csv',index=False,encoding='utf-8-sig')
        pd.DataFrame(stage_fits).to_csv(period/'fit_stats.csv',index=False,encoding='utf-8-sig')
        coefficients.extend(stage_coefs); fits.extend(stage_fits)
        print(f'[FIT] {out.name} {label}: positive={summary["positive_edge_count"]}, sampled={len(d)}, excluded positive={summary["excluded_positive_edge_count"]}')
    c = pd.concat(coefficients,ignore_index=True) if coefficients else pd.DataFrame(columns=['stage_label','model','term','estimate','std_error','p_value','status','inference'])
    f = pd.DataFrame(fits) if fits else pd.DataFrame(columns=['stage_label','model','converged'])
    pd.DataFrame(skipped,columns=['stage_label','reason']).to_csv(out/'skipped_stages.csv',index=False)
    c.to_csv(out/'coefficients_all_periods.csv',index=False,encoding='utf-8-sig')
    f.to_csv(out/'fit_stats_all_periods.csv',index=False,encoding='utf-8-sig')
    (out/'sampling_summary.json').write_text(json.dumps(samples,ensure_ascii=False,indent=2),encoding='utf-8')
    deltas=[]
    for label,start,end in args.stages:
        sf=f[f['stage_label']==label].set_index('model')
        for a,b in [('Model0','Model1'),('Model1','Model2'),('Model2','Model3')]:
            if a in sf.index and b in sf.index:
                deltas.append(dict(stage_label=label,base_model=a,augmented_model=b,
                    twice_pseudolikelihood_gain=2*(sf.loc[b,'weighted_log_pseudolikelihood']-sf.loc[a,'weighted_log_pseudolikelihood']),
                    p_value=np.nan,reference_distribution='not_calibrated',
                    valid_optimization=bool(sf.loc[a,'converged'] and sf.loc[b,'converged'])))
    pd.DataFrame(deltas,columns=['stage_label','base_model','augmented_model','twice_pseudolikelihood_gain','p_value','reference_distribution','valid_optimization']).to_csv(out/'nested_objective_comparison.csv',index=False)
    return c,f,scales


def main():
    parser=argparse.ArgumentParser(description='修订版有向网络加权伪似然点估计，不自动生成推断显著性')
    parser.add_argument('--input-dir',type=Path,default=ROOT/'data/cleaned_2011_2024')
    parser.add_argument('--hierarchy',type=Path,default=ROOT/'sorting_hierarchy.xlsx')
    parser.add_argument('--output-dir',type=Path,default=ROOT/'results/revision_run')
    parser.add_argument('--risk-set',choices=['history','observed','external'],required=True)
    parser.add_argument('--nodes-file',type=Path)
    parser.add_argument('--negative-ratio',type=int,default=5)
    parser.add_argument('--history-share',type=float,default=.25)
    parser.add_argument('--seed',type=int,default=42)
    parser.add_argument('--degree-decay',type=float,default=.5)
    parser.add_argument('--esp-decay',type=float,default=.5)
    parser.add_argument('--stages',nargs='+',default=['2016:2018','2019:2021','2022:2024'],help='如 2016:2019 2020:2024')
    parser.add_argument('--interactions',action='store_true')
    parser.add_argument('--groups',action='store_true',help='按一级技术分类分析；共享完整风险集，历史标签/活跃度限定在组内')
    parser.add_argument('--patent-type-groups',action='store_true',help='允许同一事件多重类型归属，另输出重叠诊断')
    parser.add_argument('--robustness',action='store_true',help='在同一次运行内增加比例、种子和画像置换分析')
    args=parser.parse_args()
    if args.negative_ratio < 1 or not 0<=args.history_share<=1 or not 0<=args.degree_decay<=20 or not 0<=args.esp_decay<=20:
        raise ValueError('抽样及衰减参数不合法')
    parsed=[]
    for value in args.stages:
        start,end=map(int,value.split(':'))
        if start>end: raise ValueError('阶段开始晚于结束')
        parsed.append((f'{start}-{end}',start,end))
    parsed.sort(key=lambda s:s[1])
    if any(a[2]>=b[1] for a,b in zip(parsed,parsed[1:])): raise ValueError('阶段重复或重叠')
    args.stages=parsed
    parameters={k:str(v) if isinstance(v,Path) else v for k,v in vars(args).items()}
    parameters.update(model_revision='revision-3-stage-types-v1',actor_type_policy='current_stage_unique_patent_vote_cross_role',technical_history_policy='five_complete_years_before_stage',geography_policy='unchanged_pre_stage_observations')
    data=load_model_input(args.input_dir,args.hierarchy); l2,l3=load_hierarchy(args.hierarchy)
    args.loaded_years={int(p.stem.rsplit('_',1)[1]) for p in args.input_dir.glob('ai_patent_transfer_*.csv')}
    if not set(y for _,start,end in parsed for y in range(start-5,end+1)).issubset(args.loaded_years):
        raise ValueError('缺少阶段年份或五年历史文件')
    args.universe_data=data
    inputs=[args.hierarchy,args.input_dir/'cleaning_manifest.json',*sorted(args.input_dir.glob('ai_patent_transfer_*.csv'))]
    if args.risk_set=='external':
        if not args.nodes_file: raise ValueError('external 风险集必须指定 --nodes-file')
        registry=pd.read_csv(args.nodes_file,dtype=str).fillna('')
        if {'stage_start','actor'}-set(registry): raise ValueError('节点表至少需 stage_start,actor')
        registry['stage_start']=registry['stage_start'].astype(int);registry['actor']=registry['actor'].map(actor)
        if (registry['actor']=='').any() or registry.duplicated(['stage_start','actor']).any(): raise ValueError('节点表含空值或重复')
        args.registry_data=registry;inputs.append(args.nodes_file)
    require_empty(args.output_dir)
    (args.output_dir/'RUNNING').write_text('Run incomplete until run_manifest.json exists',encoding='utf-8')
    _,_,baseline=run_suite(data,data,l2,l3,args,args.output_dir)
    if args.groups:
        for key,domain in GROUP_TO_LEVEL1.items():
            subset=data[data['level1_tags'].map(lambda tags:domain in tags)]
            run_suite(subset,subset,l2,l3,args,args.output_dir/'level1_groups'/key,allow_empty=True)
    if args.patent_type_groups:
        memberships={name:data['patent_types'].map(lambda tags:name in tags) for name in ['发明申请','发明授权']}
        overlap=dict(application_events=int(memberships['发明申请'].sum()),grant_events=int(memberships['发明授权'].sum()),
                     overlapping_events=int((memberships['发明申请']&memberships['发明授权']).sum()),mutually_exclusive=False)
        (args.output_dir/'patent_type_overlap.json').write_text(json.dumps(overlap,ensure_ascii=False,indent=2),encoding='utf-8')
        for name,key in [('发明申请','invention_application'),('发明授权','invention_grant')]:
            subset=data[memberships[name]]
            run_suite(subset,subset,l2,l3,args,args.output_dir/'patent_type_groups'/key,allow_empty=True)
    if args.robustness:
        ratio0,share0,seed0=args.negative_ratio,args.history_share,args.seed
        configs=[('baseline',ratio0,share0),('negative_ratio_3',3,share0),('negative_ratio_10',10,share0),('uniform_all_negatives',ratio0,0.)]
        sensitivity=[]
        for name,ratio,share in configs:
            args.negative_ratio,args.history_share=ratio,share
            c,_,_=run_suite(data,data,l2,l3,args,args.output_dir/'robustness'/name,baseline,only_model3=True)
            c.insert(0,'config',name);sensitivity.append(c)
        pd.concat(sensitivity).to_csv(args.output_dir/'robustness/sensitivity_coefficients.csv',index=False,encoding='utf-8-sig')
        args.negative_ratio,args.history_share=ratio0,share0
        seeds=[]
        for seed in range(seed0,seed0+5):
            args.seed=seed
            c,_,_=run_suite(data,data,l2,l3,args,args.output_dir/'robustness'/f'seed_{seed}',baseline,only_model3=True)
            c.insert(0,'seed',seed);seeds.append(c)
        seed_df=pd.concat(seeds)
        seed_df.to_csv(args.output_dir/'robustness/seed_all_coefficients.csv',index=False,encoding='utf-8-sig')
        seed_df.groupby(['stage_label','model','term'])['estimate'].agg(['mean','std','count']).to_csv(args.output_dir/'robustness/seed_aggregate.csv',encoding='utf-8-sig')
        args.seed=seed0
        run_suite(data,data,l2,l3,args,args.output_dir/'robustness/profile_shuffle',baseline,only_model3=True,shuffle=True)
    outputs={str(p.relative_to(args.output_dir)):digest(p) for p in sorted(args.output_dir.rglob('*')) if p.is_file() and p.name!='RUNNING'}
    save_manifest(args.output_dir/'run_manifest.json','model',inputs,parameters,outputs=outputs,
                  estimator='sampled_weighted_MPLE',inference_status='not_available',network_gof_status='not_run')
    (args.output_dir/'RUNNING').unlink()
    print(f'[DONE] {args.output_dir}')

if __name__=='__main__':
    main()

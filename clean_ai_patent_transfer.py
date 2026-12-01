from __future__ import annotations

import argparse
import csv
import re
import json
from revision_common import actor, text, date_iso, consolidate_events, require_empty, save_manifest
from dataclasses import dataclass
from pathlib import Path
from typing import Iterable

import pandas as pd
from openpyxl import load_workbook
from xlsx_stream import records as stream_records


ROOT = Path(__file__).resolve().parent
DATA_DIR = ROOT / "data"
SOURCE_DIR = DATA_DIR / "中国专利转让全量数据"
HIERARCHY_PATH = ROOT / "sorting_hierarchy.xlsx"
DEFAULT_OUTPUT_DIR = DATA_DIR / "cleaned_relaxed_keyword_narrowipc_2011_2024"

YEAR_PATTERN = re.compile(r"(\d{4})")
WHITESPACE_RE = re.compile(r"\s+")
HIERARCHY_SPLIT_RE = re.compile(r"[、,，\n]+")
KEYWORD_SPLIT_RE = re.compile(r"[、,，;；]+")

FOREIGN_KEYWORDS = [
    "香港",
    "澳门",
    "台湾",
    "台北",
    "新北",
    "台中",
    "台南",
    "高雄",
    "日本",
    "美国",
    "英国",
    "法国",
    "德国",
    "韩国",
    "朝鲜",
    "新加坡",
    "加拿大",
    "澳大利亚",
    "俄罗斯",
    "荷兰",
    "瑞士",
    "瑞典",
    "芬兰",
    "丹麦",
    "挪威",
    "意大利",
    "西班牙",
    "比利时",
    "奥地利",
    "印度",
    "以色列",
    "巴西",
    "墨西哥",
    "爱尔兰",
    "卢森堡",
    "United States",
    "U.S.",
    "USA",
    "Japan",
    "Tokyo",
    "Korea",
    "Singapore",
    "Germany",
    "France",
    "England",
    "United Kingdom",
    "Canada",
    "Australia",
    "Taiwan",
    "Hong Kong",
    "Macau",
]
FOREIGN_PATTERN = re.compile("|".join(re.escape(keyword) for keyword in FOREIGN_KEYWORDS), re.IGNORECASE)


@dataclass(frozen=True)
class HierarchyRule:
    level1: str
    level2: str
    level3: str
    raw_rule: str
    normalized_rule: str
    is_prefix: bool
    keywords: tuple[str, ...]

    def matches(self, ipc_code: str) -> bool:
        if not ipc_code:
            return False
        if self.is_prefix:
            return ipc_code.startswith(self.normalized_rule)
        return ipc_code == self.normalized_rule

    @property
    def specificity(self) -> tuple[int, int]:
        return (len(self.normalized_rule), 1 if not self.is_prefix else 0)

    def matched_keywords(self, abstract_text: str) -> list[str]:
        if not abstract_text:
            return []
        return [keyword for keyword in self.keywords if keyword and keyword in abstract_text]

def normalize_text(value: object) -> str:
    if value is None:
        return ""
    if isinstance(value, float) and pd.isna(value):
        return ""
    text = str(value)
    text = text.replace("\u3000", " ").replace("\xa0", " ")
    return text.strip()


def normalize_ipc(value: object) -> str:
    text = normalize_text(value).upper()
    if not text:
        return ""
    text = text.replace("／", "/").replace("－", "-").replace("（", "(").replace("）", ")")
    text = WHITESPACE_RE.sub("", text)
    return text


def pick_primary_ipc(main_ipc: object, all_ipc: object) -> str:
    primary = normalize_ipc(main_ipc)
    if primary:
        return primary
    for part in KEYWORD_SPLIT_RE.split(normalize_text(all_ipc)):
        normalized = normalize_ipc(part)
        if normalized:
            return normalized
    return ""


def normalize_match_text(value: object) -> str:
    text = normalize_text(value).lower()
    if not text:
        return ""
    return WHITESPACE_RE.sub("", text)


def normalize_tag(value: object) -> str:
    return normalize_text(value)


def normalize_org_name(value: object) -> str:
    return actor(value)


def contains_foreign_keyword(address: str) -> bool:
    return bool(FOREIGN_PATTERN.search(address))


def ordered_unique(items: Iterable[str]) -> list[str]:
    seen: set[str] = set()
    result: list[str] = []
    for item in items:
        if item and item not in seen:
            seen.add(item)
            result.append(item)
    return result


def select_most_specific_rules(matched_rules: list[HierarchyRule]) -> list[HierarchyRule]:
    if not matched_rules:
        return []
    best_specificity = max(rule.specificity for rule in matched_rules)
    return [rule for rule in matched_rules if rule.specificity == best_specificity]


def qualifies_direct_keep(rule: HierarchyRule, direct_keep_prefixes: tuple[str, ...] | None) -> bool:
    if direct_keep_prefixes is not None:
        return any(rule.normalized_rule.startswith(prefix) for prefix in direct_keep_prefixes)
    return (not rule.is_prefix) or len(rule.normalized_rule) >= 5


def parse_keywords(value: object) -> tuple[str, ...]:
    raw = normalize_text(value)
    if not raw:
        return ()
    parts = [normalize_match_text(part) for part in KEYWORD_SPLIT_RE.split(raw)]
    return tuple(keyword for keyword in parts if keyword)


def load_hierarchy_rules(path: Path) -> list[HierarchyRule]:
    df = pd.read_excel(path)
    df[["一级分类", "二级分类"]] = df[["一级分类", "二级分类"]].ffill()
    rules: list[HierarchyRule] = []

    for _, row in df.iterrows():
        level1 = normalize_tag(row["一级分类"])
        level2 = normalize_tag(row["二级分类"])
        level3 = normalize_tag(row["三级分类"])
        raw_codes = normalize_text(row["IPC分类号"])
        keywords = parse_keywords(row["关键词"])
        if not raw_codes:
            continue
        for part in HIERARCHY_SPLIT_RE.split(raw_codes):
            raw_rule = normalize_text(part)
            normalized = normalize_ipc(raw_rule)
            if not normalized:
                continue
            is_prefix = normalized.endswith("*")
            normalized_rule = normalized[:-1] if is_prefix else normalized
            rules.append(
                HierarchyRule(
                    level1=level1,
                    level2=level2,
                    level3=level3,
                    raw_rule=raw_rule,
                    normalized_rule=normalized_rule,
                    is_prefix=is_prefix,
                    keywords=keywords,
                )
            )
    return rules


def discover_source_files(source_dir: Path, years: set[int] | None) -> list[tuple[int, Path]]:
    discovered: list[tuple[int, Path]] = []
    for path in sorted(source_dir.glob("*.xlsx")):
        if path.name.startswith("~$"):
            continue
        match = YEAR_PATTERN.search(path.stem)
        if not match:
            continue
        year = int(match.group(1))
        if years is not None and year not in years:
            continue
        discovered.append((year, path))
    return discovered


def build_retained_row(
    row_values: list[object],
    kept_indices: list[int],
    output_headers: list[str],
    domestic: bool,
    matched: bool,
    matched_keywords: list[str],
    retention_basis: list[str],
    level1_tags: list[str],
    level2_tags: list[str],
    level3_tags: list[str],
) -> dict[str, object]:
    retained = {header: row_values[index] if index < len(row_values) else None for header, index in zip(output_headers, kept_indices)}
    retained["AI一级分类tags"] = "；".join(level1_tags)
    retained["AI二级分类tags"] = "；".join(level2_tags)
    retained["AI三级分类tags"] = "；".join(level3_tags)
    retained["是否国内样本"] = "是" if domestic else "否"
    retained["IPC是否命中AI分类"] = "是" if matched else "否"
    retained["AI命中关键词"] = "；".join(matched_keywords)
    retained["AI保留依据"] = "；".join(retention_basis)
    retained["清洗剔除原因"] = ""
    return retained


def main():
    parser = argparse.ArgumentParser(description='修订版 AI 专利转让清洗：日期核验、事件去重和层级路径保留')
    parser.add_argument('--source-dir', type=Path, default=SOURCE_DIR)
    parser.add_argument('--hierarchy', type=Path, default=HIERARCHY_PATH)
    parser.add_argument('--output-dir', type=Path, default=DATA_DIR / 'cleaned_revision_2011_2024')
    parser.add_argument('--years', nargs='+', type=int, default=list(range(2011, 2025)))
    parser.add_argument('--direct-keep-prefixes', nargs='*')
    parser.add_argument('--domestic-policy', choices=['legacy-proxy', 'both-addresses'], required=True,
                        help='legacy-proxy=申请人城市及受让地址代理；both-addresses=真实转让人地址及受让地址关键词筛选，均非官方国别核验')
    args = parser.parse_args()
    if len(args.years) != len(set(args.years)):
        raise ValueError('年份不能重复')
    files = discover_source_files(args.source_dir, set(args.years))
    if sorted(y for y, _ in files) != sorted(args.years):
        raise ValueError('每个请求年份须且仅须一个 xlsx；请核对缺年或同年多文件')
    rules = load_hierarchy_rules(args.hierarchy)
    if not rules:
        raise ValueError('分类表没有可用规则')
    require_empty(args.output_dir)
    retained, counts = [], []
    # Do not guess identities or date/year disagreements. Log rejected rows.
    with (args.output_dir / 'rejected_rows.csv').open('w', encoding='utf-8-sig', newline='') as f:
        reject = csv.DictWriter(f, fieldnames=['source_file', 'source_row', 'reason', 'application_id'])
        reject.writeheader()
        for filename_year, source in files:
            counter = dict(year=filename_year, raw_record_count=0, domestic_record_count=0,
                           ipc_matched_record_count=0, final_retained_record_count=0,
                           invalid_identity_date_count=0, self_loop_count=0, ambiguous_party_count=0)
            print(f'[READ] {filename_year} {source.name}',flush=True)
            wanted={'专利名称','申请号','转让生效日','转让生效年份','转让人','受让人','专利类型','转让人类型','受让人类型','申请人地址','申请人城市','受让人地址','转让人地址','IPC主分类号','IPC分类号','摘要文本','验证原始CSV文件','验证原始CSV行号'}
            headers,iterator = stream_records(source,wanted)
            nonempty = [h for h in headers if h]
            if len(set(nonempty)) != len(nonempty):
                raise ValueError(f'{source}: 重复列名')
            required = {'申请号','转让生效日','转让生效年份','转让人','受让人','专利类型','转让人类型','受让人类型','申请人地址','受让人地址','IPC主分类号','IPC分类号','摘要文本'}
            required.add('申请人城市' if args.domestic_policy == 'legacy-proxy' else '转让人地址')
            if required - set(headers):
                raise ValueError(f'{source}: 缺列 {sorted(required-set(headers))}')
            for line, row in iterator:
                counter['raw_record_count'] += 1
                if counter['raw_record_count'] % 50000 == 0:
                    print(f'[PROGRESS] {filename_year} rows={counter["raw_record_count"]} retained={counter["final_retained_record_count"]}',flush=True)
                try:
                    if any('\n' in text(row.get(col)) for col in ['转让人','受让人']):
                        counter['ambiguous_party_count'] += 1
                        raise ValueError('多行主体，需核验主体对应关系')
                    for col in ['申请号','转让人','受让人']:
                        row[col] = actor(row.get(col))
                        if not row[col]:
                            raise ValueError(f'缺少{col}')
                    if any(';' in row[col] or '\n' in row[col] for col in ['转让人','受让人']):
                        counter['ambiguous_party_count'] += 1
                        raise ValueError('多主体或多次转让串联，未验证事件对应关系，需拆分核验')
                    row['转让生效日'] = date_iso(row['转让生效日'])
                    effective_year = int(row['转让生效日'][:4])
                    supplied_year = int(float(text(row['转让生效年份'])))
                    if effective_year != filename_year or supplied_year != effective_year:
                        raise ValueError('生效日、年份字段及文件年份不一致')
                    row['转让生效年份'] = effective_year
                    if row['转让人'] == row['受让人']:
                        counter['self_loop_count'] += 1
                        raise ValueError('自环，未纳入无自环网络')
                except (ValueError, TypeError, OverflowError) as exc:
                    counter['invalid_identity_date_count'] += 1
                    reject.writerow(dict(source_file=source.name, source_row=line, reason=str(exc), application_id=text(row.get('申请号'))))
                    continue
                receiver_address = normalize_text(row['受让人地址'])
                if args.domestic_policy == 'legacy-proxy':
                    domestic = bool(normalize_text(row['申请人城市'])) and bool(receiver_address) and not contains_foreign_keyword(receiver_address)
                else:
                    sender_address = normalize_text(row['转让人地址'])
                    domestic = bool(sender_address and receiver_address) and not contains_foreign_keyword(sender_address) and not contains_foreign_keyword(receiver_address)
                if not domestic:
                    continue
                counter['domestic_record_count'] += 1
                matched = [r for r in rules if r.matches(pick_primary_ipc(row['IPC主分类号'], row['IPC分类号']))]
                if not matched:
                    continue
                counter['ipc_matched_record_count'] += 1
                abstract = normalize_match_text(row['摘要文本'])
                keyword_rules = select_most_specific_rules([r for r in matched if r.matched_keywords(abstract)])
                prefixes = tuple(normalize_ipc(x) for x in args.direct_keep_prefixes) if args.direct_keep_prefixes else None
                direct = [r for r in select_most_specific_rules(matched) if qualifies_direct_keep(r, prefixes)]
                selected = keyword_rules or direct
                if not selected:
                    continue
                counter['final_retained_record_count'] += 1
                paths = sorted({(r.level1,r.level2,'' if r.level3 == '无' else r.level3) for r in selected})
                row.update({'AI分类路径json': json.dumps(paths, ensure_ascii=False),
                            '来源文件': source.name, '来源行': line,
                            'AI保留依据': '摘要关键词' if keyword_rules else '具体IPC规则'})
                retained.append(row)

            counts.append(counter)
            print(f'[CLEAN] {filename_year}: retained rows={counter["final_retained_record_count"]}')
    if not retained:
        raise ValueError('无保留记录，查看筛选条件及 rejected_rows.csv')
    events, audit = consolidate_events(pd.DataFrame(retained))
    audit.to_csv(args.output_dir / 'event_dedup_audit.csv', index=False, encoding='utf-8-sig')
    for year in args.years:
        events[events['转让生效年份'] == year].to_csv(args.output_dir / f'ai_patent_transfer_{year}.csv', index=False, encoding='utf-8-sig')
    for row in counts:
        annual = events[events['转让生效年份'] == row['year']]
        row['retained_event_count'] = len(annual)
        row['unique_directed_edge_count'] = len(annual[['转让人','受让人']].drop_duplicates())
        row['conflicting_event_count'] = int((annual['事件冲突json'] != '{}').sum())
    pd.DataFrame(counts).to_csv(args.output_dir / 'cleaning_summary_by_year.csv', index=False, encoding='utf-8-sig')
    (args.output_dir / 'cleaning_scope_note.md').write_text(
        '本结果是经所选地址代理规则筛选的登记转让事件，不证明双方国别或市场化交易。\n'
        '同一申请号、生效日、转让人与受让人合并；标签路径取并集；类型保留多重归属；冲突属性置空。\n'
        '缺失标识、日期不符和自环进入 rejected_rows.csv；需要核验后才能用于最终样本。\n', encoding='utf-8')
    parameters = {k: str(v) if isinstance(v, Path) else v for k,v in vars(args).items()}
    save_manifest(args.output_dir / 'cleaning_manifest.json', 'cleaning', [args.hierarchy, *[p for _,p in files]], parameters,
                  outputs={p.name: __import__('revision_common').digest(p) for p in args.output_dir.glob('*.csv')})
    # These figures display actual counts only; no automatic stage selection.
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    summary = pd.DataFrame(counts).sort_values('year')
    fig, ax = plt.subplots(figsize=(9,4))
    for col in ['raw_record_count','final_retained_record_count','retained_event_count']:
        ax.plot(summary['year'], summary[col], marker='.', label=col)
    ax.set(xlabel='Effective year', ylabel='Count'); ax.legend(); fig.tight_layout()
    fig.savefig(args.output_dir / 'annual_counts.png', dpi=180); plt.close(fig)
    print(f'[DONE] unique retained events={len(events)}, directory={args.output_dir}')

if __name__ == '__main__':
    main()

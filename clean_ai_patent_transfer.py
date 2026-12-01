from __future__ import annotations

import argparse
import csv
import re
from dataclasses import dataclass
from pathlib import Path
from typing import Iterable

import pandas as pd
from openpyxl import load_workbook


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
    text = normalize_text(value)
    if not text:
        return ""
    return WHITESPACE_RE.sub("", text)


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


def process_year_file(
    year: int,
    source_path: Path,
    rules: list[HierarchyRule],
    output_dir: Path,
    direct_keep_prefixes: tuple[str, ...] | None,
) -> tuple[dict[str, object], dict[str, object]]:
    wb = load_workbook(source_path, read_only=True, data_only=True)
    ws = wb[wb.sheetnames[0]]

    rows = ws.iter_rows(values_only=True)
    raw_headers = list(next(rows))
    kept_indices = [index for index, header in enumerate(raw_headers) if normalize_text(header)]
    output_headers = [normalize_text(raw_headers[index]) for index in kept_indices]
    csv_headers = output_headers + [
        "AI一级分类tags",
        "AI二级分类tags",
        "AI三级分类tags",
        "是否国内样本",
        "IPC是否命中AI分类",
        "AI命中关键词",
        "AI保留依据",
        "清洗剔除原因",
    ]

    required_columns = ["申请人城市", "受让人地址", "IPC主分类号", "IPC分类号", "摘要文本", "转让人", "受让人"]
    missing = [column for column in required_columns if column not in output_headers]
    if missing:
        raise ValueError(f"{source_path.name} 缺少必要列: {missing}")

    header_to_index = {header: index for header, index in zip(output_headers, kept_indices)}
    output_path = output_dir / f"ai_patent_transfer_{year}.csv"

    raw_count = 0
    domestic_count = 0
    ipc_match_count = 0
    keyword_match_count = 0
    direct_keep_count = 0
    final_count = 0
    network_record_count = 0

    transferors: set[str] = set()
    assignees: set[str] = set()
    nodes: set[str] = set()
    edges: set[tuple[str, str]] = set()

    with output_path.open("w", encoding="utf-8-sig", newline="") as csv_file:
        writer = csv.DictWriter(csv_file, fieldnames=csv_headers)
        writer.writeheader()

        for row in rows:
            row_values = list(row)
            raw_count += 1

            city = normalize_text(row_values[header_to_index["申请人城市"]])
            assignee_address = normalize_text(row_values[header_to_index["受让人地址"]])

            domestic = bool(city) and bool(assignee_address) and not contains_foreign_keyword(assignee_address)
            if not domestic:
                continue

            domestic_count += 1

            ipc_code = pick_primary_ipc(
                row_values[header_to_index["IPC主分类号"]],
                row_values[header_to_index["IPC分类号"]],
            )
            matched_rules = [rule for rule in rules if rule.matches(ipc_code)]
            if not matched_rules:
                continue

            ipc_match_count += 1

            abstract_text = normalize_match_text(row_values[header_to_index["摘要文本"]])
            keyword_hit_rules = [rule for rule in matched_rules if rule.matched_keywords(abstract_text)]
            keyword_matched_rules = select_most_specific_rules(keyword_hit_rules)
            best_rules = select_most_specific_rules(matched_rules)
            direct_keep_rules = [rule for rule in best_rules if qualifies_direct_keep(rule, direct_keep_prefixes)]
            final_rules = ordered_unique(keyword_matched_rules if keyword_matched_rules else direct_keep_rules)
            if not final_rules:
                continue

            retention_basis: list[str] = []
            if keyword_matched_rules:
                keyword_match_count += 1
                retention_basis.append("摘要关键词")
            if (not keyword_matched_rules) and direct_keep_rules:
                direct_keep_count += 1
                retention_basis.append("具体IPC规则")
            final_count += 1

            level1_tags = ordered_unique(rule.level1 for rule in final_rules)
            level2_tags = ordered_unique(rule.level2 for rule in final_rules)
            level3_tags = ordered_unique(rule.level3 for rule in final_rules)
            matched_keywords = ordered_unique(
                keyword
                for rule in keyword_matched_rules
                for keyword in rule.matched_keywords(abstract_text)
            )

            retained_row = build_retained_row(
                row_values=row_values,
                kept_indices=kept_indices,
                output_headers=output_headers,
                domestic=True,
                matched=True,
                matched_keywords=matched_keywords,
                retention_basis=retention_basis,
                level1_tags=level1_tags,
                level2_tags=level2_tags,
                level3_tags=level3_tags,
            )
            writer.writerow(retained_row)

            transferor = normalize_org_name(row_values[header_to_index["转让人"]])
            assignee = normalize_org_name(row_values[header_to_index["受让人"]])
            if transferor and assignee:
                network_record_count += 1
                transferors.add(transferor)
                assignees.add(assignee)
                nodes.add(transferor)
                nodes.add(assignee)
                edges.add((transferor, assignee))

    wb.close()

    cleaning_summary = {
        "year": year,
        "source_file": source_path.name,
        "raw_record_count": raw_count,
        "domestic_record_count": domestic_count,
        "ipc_matched_record_count": ipc_match_count,
        "keyword_matched_record_count": keyword_match_count,
        "direct_keep_record_count": direct_keep_count,
        "final_retained_record_count": final_count,
        "output_file": output_path.name,
    }
    network_summary = {
        "year": year,
        "record_count": network_record_count,
        "unique_node_count": len(nodes),
        "unique_edge_count": len(edges),
        "unique_transferor_count": len(transferors),
        "unique_assignee_count": len(assignees),
    }
    return cleaning_summary, network_summary


def write_csv(path: Path, rows: list[dict[str, object]], fieldnames: list[str]) -> None:
    with path.open("w", encoding="utf-8-sig", newline="") as csv_file:
        writer = csv.DictWriter(csv_file, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)


def write_scope_note(output_dir: Path) -> None:
    note = """# 样本口径说明

- 当前输出为“AI相关专利转让”样本，不等同于“AI核心专利”样本。
- 样本保留逻辑以 `sorting_hierarchy.xlsx` 中的 IPC 分类规则为主，摘要关键词仅作为补充保留依据。
- 口径保持宽口径 AI-related 规则，以保证跨期和既有结果的可比性。
- `2011-2015` 年份可作为 `2016` 起模型的历史窗口输入，不必直接作为主分析期展示。
"""
    (output_dir / "cleaning_scope_note.md").write_text(note, encoding="utf-8")


def build_overall_network_summary(
    cleaned_files: list[tuple[int, Path]],
) -> dict[str, object]:
    nodes: set[str] = set()
    edges: set[tuple[str, str]] = set()
    transferors: set[str] = set()
    assignees: set[str] = set()
    record_count = 0

    for year, path in cleaned_files:
        del year
        with path.open("r", encoding="utf-8-sig", newline="") as csv_file:
            reader = csv.DictReader(csv_file)
            for row in reader:
                transferor = normalize_org_name(row.get("转让人"))
                assignee = normalize_org_name(row.get("受让人"))
                if not transferor or not assignee:
                    continue
                record_count += 1
                transferors.add(transferor)
                assignees.add(assignee)
                nodes.add(transferor)
                nodes.add(assignee)
                edges.add((transferor, assignee))

    return {
        "year": "ALL",
        "record_count": record_count,
        "unique_node_count": len(nodes),
        "unique_edge_count": len(edges),
        "unique_transferor_count": len(transferors),
        "unique_assignee_count": len(assignees),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="清洗中国 AI 专利转让数据并生成网络统计。")
    parser.add_argument("--years", nargs="*", type=int, help="仅处理指定年份，如 --years 2001 2002")
    parser.add_argument(
        "--output-subdir",
        default=DEFAULT_OUTPUT_DIR.name,
        help=f"输出到 data 下的子目录，默认 {DEFAULT_OUTPUT_DIR.name}",
    )
    parser.add_argument(
        "--direct-keep-prefixes",
        nargs="*",
        help="指定主IPC分类号直通前缀，如 --direct-keep-prefixes G06N3 G06N5",
    )
    args = parser.parse_args()

    selected_years = set(args.years) if args.years else None
    output_dir = DATA_DIR / args.output_subdir
    output_dir.mkdir(parents=True, exist_ok=True)
    direct_keep_prefixes = tuple(normalize_ipc(prefix) for prefix in (args.direct_keep_prefixes or [])) or None

    rules = load_hierarchy_rules(HIERARCHY_PATH)
    source_files = discover_source_files(SOURCE_DIR, selected_years)
    if not source_files:
        raise SystemExit("未发现可处理的年度源文件。")

    cleaning_rows: list[dict[str, object]] = []
    network_rows: list[dict[str, object]] = []
    cleaned_files: list[tuple[int, Path]] = []

    for year, source_path in source_files:
        print(f"[START] {year} {source_path.name}")
        cleaning_summary, network_summary = process_year_file(
            year=year,
            source_path=source_path,
            rules=rules,
            output_dir=output_dir,
            direct_keep_prefixes=direct_keep_prefixes,
        )
        print(
            "[DONE]",
            year,
            f"raw={cleaning_summary['raw_record_count']}",
            f"domestic={cleaning_summary['domestic_record_count']}",
            f"ai={cleaning_summary['final_retained_record_count']}",
        )
        cleaning_rows.append(cleaning_summary)
        network_rows.append(network_summary)
        cleaned_files.append((year, output_dir / f"ai_patent_transfer_{year}.csv"))

    overall_network_row = build_overall_network_summary(cleaned_files)
    network_rows.append(overall_network_row)

    write_csv(
        output_dir / "cleaning_summary_by_year.csv",
        cleaning_rows,
        [
            "year",
            "source_file",
            "raw_record_count",
            "domestic_record_count",
            "ipc_matched_record_count",
            "keyword_matched_record_count",
            "direct_keep_record_count",
            "final_retained_record_count",
            "output_file",
        ],
    )
    write_csv(
        output_dir / "network_summary.csv",
        network_rows,
        [
            "year",
            "record_count",
            "unique_node_count",
            "unique_edge_count",
            "unique_transferor_count",
            "unique_assignee_count",
        ],
    )
    write_scope_note(output_dir)
    print(f"[DONE] 输出目录: {output_dir}")


if __name__ == "__main__":
    main()

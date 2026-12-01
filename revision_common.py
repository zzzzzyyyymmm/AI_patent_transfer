"""Shared validation, provenance and event consolidation (revision-1)."""
from __future__ import annotations
import hashlib
import importlib.metadata
import json
import platform
import re
import unicodedata
from datetime import datetime, timezone
from pathlib import Path
import pandas as pd

VERSION = 'revision-2-full-run'
SCHEMA = 'ai-transfer-revision-2'

def text(value):
    if value is None or (not isinstance(value, (list, dict)) and pd.isna(value)):
        return ''
    return unicodedata.normalize('NFKC', str(value)).strip()

def actor(value):
    # Same normalization in all three stages; no alias/fuzzy merging.
    return re.sub(r'\s+', '', text(value))

def date_iso(value):
    if not text(value):
        raise ValueError('缺少转让生效日')
    if isinstance(value, (int, float)):
        raise ValueError('生效日为数值，需先确认 Excel 日期格式，禁止猜测')
    parsed = pd.to_datetime(value, errors='raise')
    return parsed.strftime('%Y-%m-%d')

def digest(path):
    h = hashlib.sha256()
    with Path(path).open('rb') as f:
        for part in iter(lambda: f.read(1024 * 1024), b''):
            h.update(part)
    return h.hexdigest()

def save_manifest(output, kind, inputs, parameters, **extra):
    output = Path(output)
    packages = {}
    for name in ['numpy', 'pandas', 'scipy', 'openpyxl', 'networkx', 'matplotlib']:
        try:
            packages[name] = importlib.metadata.version(name)
        except importlib.metadata.PackageNotFoundError:
            packages[name] = None
    scripts = {p.name: digest(p) for p in sorted(Path(__file__).parent.glob('*.py'))}
    payload = dict(schema=SCHEMA, version=VERSION, kind=kind,
                   created_utc=datetime.now(timezone.utc).isoformat(), python=platform.python_version(),
                   packages=packages, scripts=scripts,
                   inputs={str(Path(p).resolve()): digest(p) for p in inputs},
                   parameters=parameters, **extra)
    output.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding='utf-8')
    return digest(output)

def require_empty(path):
    path = Path(path)
    if path.exists() and any(path.iterdir()):
        raise ValueError(f'输出目录非空，请指定新的运行目录，防止混用结果：{path}')
    path.mkdir(parents=True, exist_ok=True)

def consolidate_events(frame):
    """Merge only complete exact event keys; retain provenance and tag paths.

    Type variants are retained as membership, never treated as disjoint groups.
    Conflicting actor-type/address fields are blanked and explicitly logged.
    """
    data = frame.fillna('').copy()
    rows, audit = [], []
    keys = ['申请号', '转让生效日', '转让人', '受让人']
    for key, group in data.groupby(keys, sort=True, dropna=False):
        row = group.iloc[0].to_dict()
        paths = sorted({tuple(p) for value in group['AI分类路径json'] for p in json.loads(value)})
        row['AI分类路径json'] = json.dumps(paths, ensure_ascii=False)
        for idx, col in enumerate(['AI一级分类tags', 'AI二级分类tags', 'AI三级分类tags']):
            row[col] = '；'.join(sorted({p[idx] for p in paths if p[idx] and p[idx] != '无'}))
        types = sorted({text(x) for x in group['专利类型'] if text(x)})
        row['专利类型集合json'] = json.dumps(types, ensure_ascii=False)
        row['专利类型'] = '；'.join(types)
        row['原始记录数'] = len(group)
        row['来源记录json'] = json.dumps([{'file': r['来源文件'], 'row': int(r['来源行'])} for r in group.to_dict('records')], ensure_ascii=False)
        conflicts = {}
        for col in ['转让人类型', '受让人类型', '申请人地址', '受让人地址', '转让人地址']:
            if col not in group:
                continue
            values = sorted({text(x) for x in group[col] if text(x)})
            row[col] = values[0] if len(values) == 1 else ''
            if len(values) > 1:
                conflicts[col] = values
        row['事件冲突json'] = json.dumps(conflicts, ensure_ascii=False)
        event_json = json.dumps(key, ensure_ascii=False)
        row['event_id'] = hashlib.sha256(event_json.encode()).hexdigest()
        rows.append(row)
        if len(group) > 1 or conflicts:
            audit.append({'event_id': row['event_id'], 'event_key': event_json, 'raw_rows': len(group),
                          'patent_types': row['专利类型集合json'], 'conflicts': row['事件冲突json'],
                          'sources': row['来源记录json'], 'merged_paths': row['AI分类路径json']})
    return pd.DataFrame(rows), pd.DataFrame(audit, columns=['event_id','event_key','raw_rows','patent_types','conflicts','sources','merged_paths'])

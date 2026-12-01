"""Stream selected fields from XLSX using lxml; preserve original row numbers.

Read cached scalar cells, as openpyxl(data_only=True) does. Numeric dates are
left numeric for explicit date validation rather than guessing styles/epochs.
"""
from zipfile import ZipFile
import posixpath
import re
from lxml import etree as ET

MAIN='http://schemas.openxmlformats.org/spreadsheetml/2006/main'
REL='http://schemas.openxmlformats.org/officeDocument/2006/relationships'
NS={'m':MAIN}

def _sheet(z):
    book=ET.fromstring(z.read('xl/workbook.xml'))
    first=book.find('m:sheets/m:sheet',NS)
    rid=first.get('{'+REL+'}id')
    rels=ET.fromstring(z.read('xl/_rels/workbook.xml.rels'))
    target=next(r.get('Target') for r in rels if r.get('Id')==rid)
    return target.lstrip('/') if target.startswith('/') else posixpath.normpath('xl/'+target)

def _rows(z,path,columns=None):
    with z.open(path) as f:
        for _,elem in ET.iterparse(f,events=('end',),tag='{'+MAIN+'}row',huge_tree=True,no_network=True,resolve_entities=False):
            cells={}
            for c in elem:
                ref=c.get('r','');col=re.match('[A-Z]+',ref)
                if not col: continue
                col=col.group()
                if columns is not None and col not in columns:continue
                kind=c.get('t','n')
                if kind=='inlineStr': value=''.join(c.xpath('.//m:t/text()',namespaces=NS))
                else: value=c.findtext('m:v',default='',namespaces=NS)
                cells[col]=(kind,value)
            yield int(elem.get('r')),cells
            elem.clear()
            while elem.getprevious() is not None: del elem.getparent()[0]

def _strings(z,needed):
    if not needed:return {}
    if 'xl/sharedStrings.xml' not in z.namelist():raise ValueError('Missing sharedStrings.xml')
    result={};last=max(needed)
    with z.open('xl/sharedStrings.xml') as f:
        for idx,(_,elem) in enumerate(ET.iterparse(f,events=('end',),tag='{'+MAIN+'}si',huge_tree=True,no_network=True,resolve_entities=False)):
            if idx in needed: result[idx]=''.join(elem.xpath('.//m:t/text()',namespaces=NS))
            elem.clear()
            while elem.getprevious() is not None:del elem.getparent()[0]
            if idx>=last:break
    if set(result)!=needed:raise ValueError('Invalid shared string index')
    return result

def records(path,wanted):
    """Return all header names and a generator of (Excel row number, record)."""
    z=ZipFile(path);sheet=_sheet(z)
    it=_rows(z,sheet);header_line,raw=next(it);it.close()
    hs=_strings(z,{int(v) for t,v in raw.values() if t=='s' and v})
    headers={col:(hs[int(v)] if t=='s' else v).strip() for col,(t,v) in raw.items()}
    selected={col:name for col,name in headers.items() if name in wanted}
    indices=set()
    for line,cells in _rows(z,sheet,set(selected)):
        if line==header_line:continue
        indices.update(int(v) for t,v in cells.values() if t=='s' and v)
    strings=_strings(z,indices)
    def generate():
        try:
            for line,cells in _rows(z,sheet,set(selected)):
                if line==header_line:continue
                row={name:None for name in selected.values()}
                for col,(kind,value) in cells.items():
                    if kind=='s': val=strings[int(value)] if value else None
                    elif kind=='n' and value:
                        val=float(value)
                        if val.is_integer(): val=int(val)
                    elif kind=='b':val=(value=='1')
                    else:val=value if value else None
                    row[selected[col]]=val
                yield line,row
        finally:z.close()
    return list(headers.values()),generate()

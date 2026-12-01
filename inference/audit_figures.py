"""Reproducible source, font, collision, and saved alignment audits."""
from pathlib import Path
import json,os,subprocess,sys
ROOT=Path(__file__).resolve().parents[1]
os.chdir(ROOT)
env=os.environ.copy();env['PYTHONPATH']=str(ROOT/'inference/vendor')+os.pathsep+env.get('PYTHONPATH','')
def call(script,args):
    return subprocess.run([sys.executable,str(ROOT/'inference/qa'/script),*map(str,args)],capture_output=True,text=True,env=env)
source=call('validate_figure.py',['inference/plot_diagnostics.py','--backend','python','--json'])
source_path=ROOT/'reports/inference/figure_source_audit.json';source_path.write_text(source.stdout)
rows=[]
for path in sorted((ROOT/'reports/inference/figures').glob('*/*/*.pdf')):
    font=call('audit_pdf_text.py',[path,'--json'])
    path.with_suffix('.font-audit.json').write_text(font.stdout)
    collision=call('audit_figure_collisions.py',[path,'--json-out',path.with_suffix('.collision-audit.json')])
    alignment=json.loads(path.with_suffix('.alignment.json').read_text())
    rows.append(dict(file=str(path.relative_to(ROOT)),font_exit=font.returncode,collision_exit=collision.returncode,
                     collision_summary=collision.stdout[-1500:],alignment_audit=alignment))
    print(path.name,'font',font.returncode,'collision',collision.returncode,flush=True)
(ROOT/'reports/inference/figure_audit_summary.json').write_text(json.dumps(rows,ensure_ascii=False,indent=2))
if source.returncode or any(r['font_exit'] or r['collision_exit'] for r in rows):raise SystemExit('Figure QA failed; inspect audit files.')

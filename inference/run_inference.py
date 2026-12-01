"""Resume validated network simulations and build guarded inference outputs.

Run from coding_re with the tested Python 3.11 environment. Existing complete
simulations are reused; incomplete simulation directories are never overwritten.
"""
from pathlib import Path
import argparse,json,os,subprocess,sys,time,signal
ROOT=Path(__file__).resolve().parents[1]
STAGES=['2016-2018','2019-2021','2022-2024']
def run(args,log=None,timeout=None):
    print('[RUN]',*map(str,args),flush=True)
    if log:
        log.parent.mkdir(parents=True,exist_ok=True)
        with log.open('w') as f:
            proc=subprocess.Popen(list(map(str,args)),cwd=ROOT,stdout=f,stderr=subprocess.STDOUT,start_new_session=True)
            try:returncode=proc.wait(timeout=timeout)
            except subprocess.TimeoutExpired:
                os.killpg(proc.pid,signal.SIGINT)
                try:proc.wait(timeout=10)
                except subprocess.TimeoutExpired:os.killpg(proc.pid,signal.SIGTERM);proc.wait()
                return False
        if returncode:raise RuntimeError(f'Failed ({returncode}); see {log}')
        return True
    subprocess.run(list(map(str,args)),cwd=ROOT,check=True);return True

def main():
    p=argparse.ArgumentParser();p.add_argument('--stages',nargs='+',choices=STAGES,default=STAGES)
    p.add_argument('--modes',nargs='+',choices=['final','triadic'],default=['final','triadic'])
    p.add_argument('--native',action='store_true',help='Also attempt unqualified native MCMLE; never grants inference automatically')
    p.add_argument('--native-seconds',type=int,default=2700,help='Maximum wall seconds per new native fit')
    a=p.parse_args();os.chdir(ROOT);logs=ROOT/'logs/inference'
    if not (ROOT/'R_library/aicov/DESCRIPTION').exists():
        run(['R','CMD','INSTALL','--library=R_library','inference/aicov'],logs/'install_aicov.log')
    if not all((ROOT/'results/inference/inputs'/s/'metadata.json').exists() for s in a.stages):
        run([sys.executable,'inference/prepare_inputs.py'],logs/'prepare_inputs.log')
    run([sys.executable,'inference/validate_engine.py'],logs/'engine_validation.log')
    for stage in a.stages:
        run(['Rscript','inference/verify_statnet.R',stage],logs/f'verify_{stage}.log')
        for mode in a.modes:
            base=ROOT/'results/inference'/stage/mode
            if not (base/'simulation_complete.json').exists():
                if base.exists() and any(base.iterdir()):raise RuntimeError(f'Incomplete simulation at {base}; inspect and move aside before restart.')
                run(['Rscript','inference/run_network_mcmc.R',stage,mode],logs/f'mcmc_{stage}_{mode}.log')
            if not (base/'score_validation.json').exists():
                run([sys.executable,'inference/evaluate_networks.py',stage,'--mode',mode],logs/f'scores_{stage}_{mode}.log')
            run(['Rscript','inference/mcmc_diagnostics.R',stage,mode])
            run([sys.executable,'inference/analyse_stage.py',stage,'--mode',mode])
            if mode=='triadic':run([sys.executable,'inference/plot_diagnostics.py',stage,'--mode',mode])
        if a.native:
            out=ROOT/'results/inference'/stage/'mcmle';out.mkdir(exist_ok=True)
            if not (out/'fit_status.json').exists():
                if list(out.glob('checkpoint_*.RData')):raise RuntimeError(f'Native checkpoints exist at {out}; inspect them before restarting a fit.')
                completed=run(['Rscript','inference/fit_mcmle.R',stage],logs/f'mcmle_{stage}.log',a.native_seconds)
                if not completed:(out/'fit_status.json').write_text(json.dumps(dict(stage=stage,completed=False,status='stopped_at_computational_limit',time_limit_seconds=a.native_seconds,formal_inference_released=False)))
    run([sys.executable,'inference/audit_figures.py'])
    run([sys.executable,'inference/finalize_inference.py'])
if __name__=='__main__':main()

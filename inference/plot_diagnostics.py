"""Observed networks vs all retained joint-ERGM draws; diagnostic figures only."""
from pathlib import Path
import argparse,json,sys
import numpy as np
import pandas as pd
import matplotlib as mpl
mpl.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.transforms import ScaledTranslation
from matplotlib.ticker import MaxNLocator
sys.path.insert(0,str(Path(__file__).resolve().parent/'qa'))
from audit_panel_alignment import require_matplotlib_panel_alignment
ROOT=Path(__file__).resolve().parents[1]
mpl.rcParams.update({'font.family':'sans-serif','font.sans-serif':['Arial','DejaVu Sans'],
    'font.size':7.5,'axes.labelsize':7.5,'axes.titlesize':8,'legend.fontsize':7,
    'pdf.fonttype':42,'svg.fonttype':'none','axes.spines.top':False,'axes.spines.right':False,
    'axes.linewidth':.7,'legend.frameon':False})
COLORS=['#246A91','#B57536','#5E7891','#789A70']

def label(ax,letter):
    ax.text(0,1,letter,transform=ax.transAxes+ScaledTranslation(-11/72,4/72,ax.figure.dpi_scale_trans),weight='bold',fontsize=9,ha='left',va='bottom')

def save(fig,path):
    fig.canvas.draw()
    require_matplotlib_panel_alignment(fig,json_out=str(path)+'.alignment.json',
        overlay_svg=str(path)+'.alignment.svg',tolerance_pt=1.5,gutter_tolerance_pt=1.5,require_panel_labels=len(fig.axes)>1,strict=True)
    fig.savefig(str(path)+'.pdf',bbox_inches='tight')
    fig.savefig(str(path)+'.svg',bbox_inches='tight')
    fig.savefig(str(path)+'.png',dpi=300,bbox_inches='tight')
    plt.close(fig)

def main():
    p=argparse.ArgumentParser();p.add_argument('stage');p.add_argument('--mode',default='triadic');a=p.parse_args()
    base=ROOT/'results/inference'/a.stage/a.mode
    target=ROOT/'reports/inference/figures'/a.stage/a.mode;target.mkdir(parents=True,exist_ok=True)
    data=pd.read_csv(base/'network_statistics.csv');topology=pd.read_csv(base/'topology_samples.csv')
    meta=json.loads((ROOT/'results/inference/inputs'/a.stage/'metadata.json').read_text())
    observed=dict(zip(meta['terms'],meta['observed_statistics']))
    fig,axes=plt.subplots(3,1,figsize=(180/25.4,145/25.4),sharex=True)
    fig.subplots_adjust(left=.14,right=.97,bottom=.1,top=.86,hspace=.45)
    for ax,letter,key,title in zip(axes,'abc',['edges_term','gwesp_term','geo_prox'],['Edges','OTP GWESP','Same-province edges']):
        for c,color in zip(sorted(data.chain.unique()),COLORS):
            subset=data[data.chain==c]
            ax.plot(subset.draw,subset[key],lw=.85,color=color,label=f'Chain {c}')
        ax.axhline(observed[key],color='#222222',ls='--',lw=.9,label='Observed network')
        ax.set_ylabel(title);ax.set_xlim(1,data.draw.max());ax.yaxis.set_major_locator(MaxNLocator(nbins=4,integer=key!='gwesp_term'));label(ax,letter)
    axes[-1].set_xlabel('Retained draw')
    handles,labels=axes[0].get_legend_handles_labels();fig.legend(handles,labels,loc='upper center',ncol=5,bbox_to_anchor=(.54,.94))
    fig.suptitle(f'{a.stage}: joint-network MCMC diagnostics ({a.mode})',y=.995,fontsize=9)
    save(fig,target/'mcmc_traces')
    observed_top=json.loads((base/'observed_topology.json').read_text())
    fig,axes=plt.subplots(1,3,figsize=(180/25.4,80/25.4),sharey=True)
    fig.subplots_adjust(left=.09,right=.98,bottom=.32,top=.76,wspace=.28)
    specifications=[('indegree',['0','1','2','3','4','5_9','10_19','20_plus'],['0','1','2','3','4','5-9','10-19','20+'],'In-degree'),
                    ('outdegree',['0','1','2','3','4','5_9','10_19','20_plus'],['0','1','2','3','4','5-9','10-19','20+'],'Out-degree'),
                    ('otp_esp',['0','1','2','3','4','5_plus'],['0','1','2','3','4','5+'],'OTP edgewise partners')]
    for ax,letter,(prefix,bins,labels,title) in zip(axes,'abc',specifications):
        columns=[f'{prefix}_fraction_{x}' for x in bins]
        samples=topology[columns].to_numpy();low,median,high=np.quantile(samples,[.025,.5,.975],axis=0);x=np.arange(len(bins))
        ax.fill_between(x,low,high,color='#BFD9E7',alpha=.8,label='Central 95% simulation envelope')
        ax.plot(x,median,'o-',ms=2.5,lw=.8,color=COLORS[0],label='Simulation median')
        ax.plot(x,[observed_top[c] for c in columns],'s-',ms=2.5,lw=1,color='#222222',label='Observed network')
        ax.set_xticks(x,labels,rotation=90,ha='right',rotation_mode='anchor');ax.set_xlabel(title);ax.set_ylim(-.025,1.03);ax.set_yticks(np.linspace(0,1,6));label(ax,letter)
    axes[0].set_ylabel('Fraction')
    handles,labels=axes[0].get_legend_handles_labels();fig.legend(handles,labels,loc='upper center',ncol=3,bbox_to_anchor=(.54,.925))
    fig.suptitle(f'{a.stage}: provisional simulated distributions ({a.mode})',y=.995,fontsize=9)
    save(fig,target/'degree_and_shared_partners')
    metrics=['edges','isolated_node_fraction','weak_component_count','largest_wcc_fraction','reciprocity','mean_path_largest_wcc_8_sources']
    names=['Edges','Isolated nodes','Weak components','Largest weak component','Reciprocity','Mean distance in largest component']
    samples=topology[metrics].to_numpy();mean=samples.mean(axis=0);sd=samples.std(axis=0,ddof=1)
    assert (sd>0).all(),'Zero-variance metric needs an explicit constant display'
    low,high=np.quantile(samples,[.025,.975],axis=0);y=np.arange(len(metrics))
    fig,ax=plt.subplots(figsize=(180/25.4,90/25.4));fig.subplots_adjust(left=.40,right=.97,bottom=.20,top=.80)
    ax.hlines(y,(low-mean)/sd,(high-mean)/sd,color=COLORS[0],lw=4,label='Central 95% simulation range')
    ax.scatter((np.array([observed_top[m] for m in metrics])-mean)/sd,y,s=22,marker='D',color='#222222',label='Observed network',zorder=4)
    ax.axvline(0,color='#A5A5A5',lw=.7);ax.set_yticks(y,names);ax.invert_yaxis()
    ax.set_xlabel('Deviation from simulated mean (simulation SD units)')
    fig.legend(loc='upper center',ncol=2,bbox_to_anchor=(.55,.93))
    fig.suptitle(f'{a.stage}: provisional network structure discrepancies ({a.mode})',y=.995,fontsize=9)
    save(fig,target/'network_structure')
    (target/'caption.md').write_text('Four model-based MCMC chains on the complete fixed node set. Traces show every retained draw; dashed lines are the observed network statistics. Shading/ranges are pointwise central 95% simulation envelopes, not parameter confidence intervals. Degree and shared-partner fractions retain all bins. Distance is approximated from eight sources in the largest weak component. The chains failed convergence checks: envelopes are provisional diagnostics and cannot establish a formal goodness-of-fit rejection. The plots do not establish model adequacy.\n',encoding='utf-8')
    print('[PLOTTED]',a.stage,a.mode,target)
if __name__=='__main__':main()

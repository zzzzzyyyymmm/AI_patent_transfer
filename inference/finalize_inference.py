"""Build auditable human reports; unvalidated p-values never enter release tables."""
from pathlib import Path
import hashlib,json,platform,sys
from datetime import datetime
from zoneinfo import ZoneInfo
import numpy as np
import pandas as pd
ROOT=Path(__file__).resolve().parents[1]
STAGES=['2016-2018','2019-2021','2022-2024']
OUT=ROOT/'reports/inference';OUT.mkdir(parents=True,exist_ok=True)
def read(path):return json.loads(path.read_text())
def md(frame):
    rows=['| '+' | '.join(map(str,frame.columns))+' |','| '+' | '.join(['---']*len(frame.columns))+' |']
    for _,r in frame.iterrows():
        rows.append('| '+' | '.join('—' if pd.isna(v) else (f'{v:.4g}' if isinstance(v,float) else str(v)) for v in r)+' |')
    return '\n'.join(rows)
def sha(path):
    h=hashlib.sha256()
    with path.open('rb') as f:
        for block in iter(lambda:f.read(2**20),b''):h.update(block)
    return h.hexdigest()
def main():
    rows=[];gofs=[];candidate=[];release=[];joints=[];native=[]
    for stage in STAGES:
        statuses={}
        for mode in ['final','triadic']:
            base=ROOT/'results/inference'/stage/mode;s=read(base/'inference_status.json');statuses[mode]=s
            rows.append(dict(stage=stage,proposal='TNT' if mode=='final' else 'SPDyad',networks=s['simulated_networks'],
                max_rhat=s['max_rank_normalized_split_folded_rhat'],min_ess=s['min_effective_sample_size'],
                max_score_mean_mc_z=s['max_score_centering_z'],mixing_pass=s['mixing_pass'],
                covariance_pass=s['covariance_pass'],conditional_inference_valid=s['conditional_model_inference_valid'],
                paper_ready=s['paper_ready_mechanism_inference']))
            g=pd.read_csv(base/'gof_envelopes.csv');g.insert(0,'proposal',mode);g.insert(0,'stage',stage);gofs.append(g)
            c=pd.read_csv(base/'coefficients_godambe.csv');c.insert(1,'proposal',mode);candidate.append(c)
        c=pd.read_csv(ROOT/'results/inference'/stage/'final/coefficients_godambe.csv')
        both=all(s['conditional_model_inference_valid'] for s in statuses.values())
        c['both_proposals_inference_valid']=both
        if not both:
            c[['std_error','wald_z','p_wald_two_sided','ci95_lower','ci95_upper']]=np.nan
            c['conditional_model_inference_valid']=False;c['paper_ready_mechanism_inference']=False
        c=c.drop(columns='godambe_se_candidate');release.append(c)
        j=pd.read_csv(ROOT/'results/inference'/stage/'final/joint_wald_tests.csv')
        if not both:
            j[['wald_chi2','p_value']]=np.nan;j['conditional_model_inference_valid']=False;j['paper_ready_mechanism_inference']=False
        joints.append(j)
        path=ROOT/'results/inference'/stage/'mcmle/fit_status.json'
        status=read(path) if path.exists() else {'status':'running_or_unfinished','completed':False}
        native.append(dict(status,stage=stage))
    summary=pd.DataFrame(rows);summary.to_csv(OUT/'三阶段_MCMC与推断状态.csv',index=False,encoding='utf-8-sig')
    gof=pd.concat(gofs,ignore_index=True);gof.to_csv(OUT/'三阶段_暂定网络拟合包络.csv',index=False,encoding='utf-8-sig')
    pd.concat(candidate,ignore_index=True).to_csv(OUT/'内部候选标准误_不可用于论文.csv',index=False,encoding='utf-8-sig')
    table=pd.concat(release,ignore_index=True);table['p_holm_24_core_tests']=np.nan
    core=table.term.str.startswith('channel__')|table.term.isin(['direct_share_std','bridge_share_std'])
    if table.loc[core,'p_wald_two_sided'].notna().all() and core.sum()==24:
        ix=table.loc[core].sort_values('p_wald_two_sided').index
        adjusted=np.maximum.accumulate(table.loc[ix,'p_wald_two_sided'].to_numpy()*np.arange(24,0,-1))
        table.loc[ix,'p_holm_24_core_tests']=np.minimum(adjusted,1.)
    table.to_csv(OUT/'三阶段_正式推断发布表.csv',index=False,encoding='utf-8-sig')
    pd.concat(joints,ignore_index=True).to_csv(OUT/'三阶段_联合Wald检验.csv',index=False,encoding='utf-8-sig')
    (OUT/'最大似然尝试状态.json').write_text(json.dumps(native,ensure_ascii=False,indent=2))
    availability=pd.DataFrame([
        ['清洗后事件、阶段节点和边数','可用，有样本范围限制','作为严格清洗样本的描述；不能代表全部复杂转让事件'],
        ['当期一致主体类型与五年历史标签','可用，有测量限制','可写入方法、覆盖率与冲突审计；类型来自数据库，未逐项独立验证'],
        ['Model0—Model3分离检查','可用','限定本轮抽样设计和数值容差：未检出分离；不等于联合ERGM收敛'],
        ['Model3加权MPLE系数','仅探索性','可报告带明确限定的点估计，不加显著性星号或写成确定机制'],
        ['正式标准误、95%置信区间和p值','不可用','Godambe候选协方差已计算，网络MCMC未通过；正式发布列留空'],
        ['六通道、两技术变量联合Wald检验','不可用','检验代码已补齐，推断前提未通过；无有效检验值发布'],
        ['网络拟合图与包络','仅诊断用途','可展示算法漂移与未收敛；不能作为已通过拟合或正式拒绝的证据'],
        ['AUC与Brier','仅样本内条件指标','不能替代联合网络拟合、时间外预测或泛化能力'],
        ['MCMLE参数与标准误','暂不可用','见最大似然尝试状态；检查点不是已收敛估计'],
        ['跨阶段系数变化、因果机制与完整稳健性','未完成','未检验跨期差异；标准化尺度不同，历史窗口重叠；未完成分组/风险集稳健性']
    ],columns=['结果','论文使用状态','解释边界'])
    availability.to_csv(OUT/'论文结果可用性清单.csv',index=False,encoding='utf-8-sig')
    obs=[];descriptive=[]
    for stage in STAGES:
        m=read(ROOT/'results/inference/inputs'/stage/'metadata.json')
        t=read(ROOT/'results/inference'/stage/'triadic/observed_topology.json')
        obs.append(dict(阶段=stage,节点=m['n'],边=t['edges'],弱连通分量=t['weak_component_count'],最大分量占比=t['largest_wcc_fraction'],互惠率=t['reciprocity'],孤立节点比例=t['isolated_node_fraction']))
        nodes=pd.read_csv(ROOT/'results/inference/inputs'/stage/'nodes.csv')
        edges=pd.read_csv(ROOT/'results/inference/inputs'/stage/'edges.csv')
        active=np.r_[False,nodes.active_id.to_numpy()>0];geo=np.r_[False,nodes.province_code.to_numpy()>0]
        tails=edges['tail'].to_numpy();heads=edges['head'].to_numpy()
        descriptive.append(dict(stage=stage,nodes=m['n'],directed_binary_edges=t['edges'],density=t['edges']/(m['n']*(m['n']-1)),
            mean_outdegree=t['edges']/m['n'],reciprocity=t['reciprocity'],weak_component_count=t['weak_component_count'],
            largest_wcc_fraction=t['largest_wcc_fraction'],isolated_node_fraction=t['isolated_node_fraction'],
            historical_profile_nodes=int(active.sum()),historical_profile_node_fraction=float(active.sum()/m['n']),
            positive_edges_both_profiles=int((active[tails]&active[heads]).sum()),
            historical_province_known_nodes=int(geo.sum()),historical_province_known_node_fraction=float(geo.sum()/m['n']),
            positive_edges_both_provinces_known=int((geo[tails]&geo[heads]).sum()),
            isolated_fraction_interpretation='zero by selection of current transfer participants',
            target='strict cleaned sample; current-participant node set; not all national patent owners'))
    pd.DataFrame(descriptive).to_csv(OUT/'可用于描述的三阶段网络统计.csv',index=False,encoding='utf-8-sig')
    native_display=pd.DataFrame([dict(阶段=x['stage'],状态=x.get('status','未核验完成状态'),检查点迭代=x.get('latest_checkpoint_iteration',np.nan),本次模拟样本量=x.get('current_MCMC_sample_size',np.nan),最近步长=x.get('last_step_length',np.nan),已达容差=x.get('last_adequate',False)) for x in native])
    display=summary.rename(columns={'stage':'阶段','proposal':'提议方法','networks':'保留网络数','max_rhat':'最大Rhat','min_ess':'最小ESS','mixing_pass':'混合通过'})[['阶段','提议方法','保留网络数','最大Rhat','最小ESS','混合通过']]
    report=f'''# 正式推断与网络拟合诊断报告

生成时间：{datetime.now(ZoneInfo('Asia/Shanghai')).isoformat(timespec='seconds')}。

本轮已经补齐依赖网络模拟的Godambe标准误、双侧Wald检验、95%置信区间、联合Wald检验及网络拟合诊断代码，并在修正后的真实三阶段Model3上运行。三个阶段、两种提议方法均未通过MCMC混合检查，因此目前没有可用于论文显著性结论的正式标准误或p值。正式发布表保留点估计，将标准误、区间、p值留空；内部候选数值另存并明确标为不可用于论文。不能把“成功算出协方差矩阵”当成“推断已验证”。

本结论不意味着数据不能形成论文。已完成的样本清洗、分类、描述结果和数值检查仍有价值；当前主模型的推断与联合网络生成过程还需要解决。上一份三阶段重跑报告中的“数值收敛”指加权伪似然优化，此处进一步检验联合ERGM模拟收敛，两者并不矛盾。

## 模型、数据和检验单位

本轮直接复用2011—2024全量原始输入所形成的严格清洗样本，不重复筛选数据，不改变上一轮的类型规则、历史技术标签、节点集、抽样和点估计。每个阶段单独一个观测网络；256个模拟网络是计算用样本，不是256次独立经验观测。阶段2016—2018、2019—2021、2022—2024分别使用2011—2015、2014—2018、2017—2021的历史技术信息。

网络边表示该阶段主体对之间是否发生过转让，是有向二元边；逆概率权重校正负主体对抽样，并不是把转让频次作为加权网络因变量。可用于描述的三阶段网络统计.csv另列密度、历史画像和地理信息覆盖。

只对各阶段完整Model3的18个可估参数进行本轮推断。两项类型缺失控制恒为0，未作为参数交给模拟器；Model0—Model2仍保留此前的点估计和分离检查，尚未获得网络校准的显著性。本轮没有恢复原稿普通逻辑回归标准误、伪似然差的普通LR检验或星号。

{md(pd.DataFrame(obs))}

Python与Statnet完整观测网络统计量差异小于6×10⁻⁹；实际正负主体对的GWESP等变更量核对通过。紧凑存储的技术协变量与全部实际拟合样本的最大误差小于1.5×10⁻¹⁴；抽样、权重及18列设计与原拟合逐行核对通过。每阶段首个模拟网络的Hessian亦通过有限差分核验。证据见results/inference/engine_validation.json及各阶段statnet_validation.json、score_validation.json。另从正式输出的真实模拟图中独立复算48张图的边数、GWESP和入出度统计量，最大绝对差异小于2×10⁻⁸；54行主模型发布表保护检查通过，0行发布未经验证的正式推断，见output_validation.json。上述是实现核验，不能替代统计假设验证。

## 标准误与显著性检验怎样计算

估计量仍为上一轮逆概率加权MPLE。在固定节点、当期类型、历史技术/地理/活跃度协变量及标准化参数的条件下，按完整有向ERGM联合分布模拟网络。每张模拟网络重新计算完整OTP GWESP和度变更量，再按同一方案重抽负主体对：保留全部正边，负样本约为正边5倍，历史关系分层份额0.25，保留真实纳入概率的倒数权重。

对每张网络计算U=Σw·x·(y−p)、H=Σw·p(1−p)·xx′，以模拟平均H和边际Var(U)构造V=H⁻¹Var(U)H⁻¹。这里估计的是网络依赖和负样本抽样共同作用下的估计方差；不把每条边当作独立网络，也不把链的长期方差误当成Var(U)。ESS用于Monte Carlo质量和均值得分误差。协方差、标准误和检验均条件于冻结的数据处理及协变量，未传播名称合并、分类、技术标签、地址和标准化估计的不确定性。

单参数采用双侧Wald检验和正态近似95%区间；六通道与两项技术关系统计量分别设置联合Wald检验。核心六通道加两技术变量跨三阶段共24项，只有全部有效p值齐备才给Holm校正。当前条件未满足，联合检验和Holm列也留空。这是大网络上的模型依赖近似，不是有限样本精确检验。

方法依据：[Schmid与Hunter，2023](https://jds-online.org/journal/JDS/article/1330/info)讨论了MPLE独立性标准误的不足及模拟Godambe修正；[ergm官方手册](https://cloud.r-project.org/web/packages/ergm/refman/ergm.html)提供Godambe、bootstrap和MCMC控制说明。本项目将方案扩展为重复实际分层负抽样设计，相关假设与数值校验均单独记录，不能声称已由软件文档验证本研究的实证有效性。

## 实际模拟和收敛结果

两种提议方法为Statnet TNT与SPDyad（三元组辅助提议），目标分布、参数和网络空间相同。各阶段各方法4条链，从观测网络和空网络交替初始化；每链初始丢弃10,000,000次提议，间隔500,000次提议保留一张网络，64张/链，共256张。分4批运行，后续批次额外丢弃500,000次提议。两套正式模拟合计1,536张网络，全部完成得分计算；预实验另存，不混入正式方差样本。

诊断门槛是最大秩归一化分半/折叠Rhat≤1.05、最小ESS≥100、至少256张有效网络、所有随机诊断有限、均值得分最大Monte Carlo标准化绝对值≤4、缩放Hessian条件数<10¹²和有效半正定协方差。不是预注册阈值。除单个方案外，汇总发布表还要求两种方案都通过。两个方案均失败的本轮不存在选择“较好看的方案”发布显著性。

{md(display)}

所有协方差矩阵均通过本轮数值条件检查，但所有混合检查失败；部分阶段均值得分也偏离0。轨迹中可见持续漂移和链间差异，特别涉及闭合、历史技术/地理等模式。因此不能把当前链的经验方差当作已经稳定的抽样方差，不能根据候选标准误生成正式星号。[Statnet官方教程](https://statnet.org/workshop-ergm/ergm_tutorial.html)也将估计收敛检查与拟合评估区分处理。

## 网络拟合诊断发现与限制

已计算边数、孤立节点比例、弱连通分量数、最大弱连通分量占比、互惠率、最大分量内平均距离、入度/出度分布和OTP边共享伙伴分布。距离只用最大弱连通分量内8个随机起点近似，附带起点抽样误差。其余列按完整固定节点集计算，保留孤立节点和全部直方图分箱。图中95%范围是逐指标模拟包络，不是参数置信区间；simulation_tail_area也不是重新估计校准后的精确拟合检验p值。

目前暂定包络在孤立节点、最大连通分量等指标上与观测网络出现偏差；某些链持续走向更高密度/更高闭合区域。由于链尚未稳定，包络只用于定位问题，不能据此正式宣称模型通过、正式拒绝模型或证明数学上不可估。具体数值见三阶段_暂定网络拟合包络.csv，9幅诊断图在figures各阶段triadic目录。

节点集由当期转让参与者构成，所以观测孤立节点比例为0是选样结果。无约束模型却允许这些节点成为孤立节点，说明风险集选择与生成空间还需协调。不能只在模拟时强行“无孤立节点”而继续使用原MPLE；这种约束会改变条件概率和估计目标。应先论证外生候选主体全集及其进入风险集时间，或明确采用条件于参与的网络模型，再相应修改估计与诊断。新增互惠等项、调整闭合项或衰减参数也应有实质依据和预定比较方案，不能为获得显著性逐项试删。

## 额外最大似然尝试

同一18统计量下，另行尝试Statnet原生MCMLE，未覆盖加权MPLE结果。2016—2018曾先从原MPLE参数启动自适应试算，未取得最终估计；随后三阶段仅降低GWESP和稀少地理模式的初始系数，全部参数仍可自由更新，估计目标不变。追加固定批量尝试在持续未达容差、样本量反复扩大且步长很小后，约36分钟/阶段时人工停止，保留检查点；并非已跑完配置的最多40次迭代，更不能据此证明MLE不存在。实际时长和停止原因见native_stop_audit.json。当前结果状态以最大似然尝试状态.json为准，检查点、日志和优化历史均保留。未完成收敛及独立四链后验参数模拟核验前，MCMLE参数、协方差和任何软件输出p值都属于候选结果，不能与已验证正式推断混用。这里的“后验参数模拟”指估计之后在固定估计参数下模拟网络，并非贝叶斯后验。

{md(native_display)}

## 哪些可以写进论文

{md(availability)}

稀少通道仍需特别谨慎：2016—2018学校→科研单位和科研单位→学校正边仅6、4条；2019—2021科研单位→学校仅3条。即使未来MCMC通过，也不能忽略稀疏支持和区间稳定性。历史技术画像有记录的主体仅占当前节点的小部分；当期类型齐全不等于历史技术或地理信息齐全。

清洗隔离的复杂主体/日期事件、主体实体同名异名核验、地址来源与缺失机制、分类冲突及未传播的测量误差仍未解决。当前数据支持的是严格清洗样本内的阶段性条件关联，尚不能支持全国全部专利转让总体、跨期差异显著性或因果机制。下一步的优先级为：确定与研究问题一致的风险主体和参与条件；据此确定网络样本空间和结构项；再重新估计、检验混合与拟合；通过后发布正式区间与检验。现有数据不是自动作废，也不能直接凭本轮系数完成机制检验论文。

## 文件和复现

代码入口为inference/run_inference.py，运行说明见inference/README.md。results/inference保存真实模拟网络、统计量、得分、Hessian、候选协方差和状态；reports/inference保存本报告、发布表、可用性清单和图件；logs/inference保存运行日志。inference/provenance_manifest.json记录源代码、输入元信息、结果表和图件哈希。原results/main_observed点估计和清洗数据未覆盖。
'''
    # Avoid any Bayesian language for fixed-parameter post-estimation simulations.
    report=report.replace('独立四链后验参数模拟核验','独立四链估计后网络模拟核验').replace('这里的“后验参数模拟”指估计之后在固定估计参数下模拟网络，并非贝叶斯后验。','')
    (OUT/'正式推断与网络拟合诊断报告.md').write_text(report,encoding='utf-8')
    from check_inference_outputs import main as check_outputs
    check_outputs()
    paths=list((ROOT/'inference').glob('*.py'))+list((ROOT/'inference').glob('*.R'))+list((ROOT/'inference').glob('*.md'))+list((ROOT/'inference/aicov').rglob('*.c'))+list((ROOT/'inference/aicov').rglob('*.R'))
    paths+=list((ROOT/'results/inference/inputs').glob('*/*'))+list(OUT.glob('*.csv'))+list(OUT.glob('*.md'))+list(OUT.glob('*.json'))+list((OUT/'figures').glob('*/*/*'))
    paths += [ROOT/'results/main_observed/run_manifest.json', ROOT/'sorting_hierarchy.xlsx', OUT/'R_session_info.txt']
    paths += [ROOT/'fit_ai_transfer_ergm.py', ROOT/'revision_common.py', ROOT/'requirements-tested.txt', ROOT/'README.md']
    paths += [p for p in (ROOT/'results/inference').rglob('*') if p.is_file()]
    paths += [p for p in (ROOT/'inference/aicov').rglob('*') if p.is_file()]
    for stage in STAGES:
        paths+=list((ROOT/'results/inference'/stage).glob('*/fit_status.json'))+list((ROOT/'results/inference'/stage).glob('*/inference_status.json'))+list((ROOT/'results/inference'/stage).glob('*/simulation_complete.json'))+list((ROOT/'results/inference'/stage).glob('*/settings.json'))
    manifest=dict(generated_at=datetime.now(ZoneInfo('Asia/Shanghai')).isoformat(),python=sys.version,platform=platform.platform(),files={str(p.relative_to(ROOT)):sha(p) for p in sorted(set(paths)) if p.is_file()})
    (ROOT/'inference/provenance_manifest.json').write_text(json.dumps(manifest,ensure_ascii=False,indent=2))
    print('[DONE] guarded tables and report',OUT)
if __name__=='__main__':main()

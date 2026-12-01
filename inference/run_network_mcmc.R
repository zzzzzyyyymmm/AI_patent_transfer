source('inference/ergm_runtime.R')
args<-commandArgs(trailingOnly=TRUE);stage<-args[1];mode<-if(length(args)>1)args[2] else 'pilot'
s<-load_stage(stage);blob<-s$blob
validated<-fromJSON(file.path('results/inference',stage,'statnet_validation.json'));stopifnot(validated$passed)
settings<-if(mode=='pilot')list(chains=4L,samples=16L,burnin=1000000L,interval=100000L,batch=16L) else list(chains=4L,samples=64L,burnin=10000000L,interval=500000L,batch=16L)
if(mode=='smoke')settings<-list(chains=1L,samples=2L,burnin=100000L,interval=10000L,batch=2L)
out<-file.path('results/inference',stage,mode);dir.create(out,recursive=TRUE,showWarnings=FALSE)
write_json(settings,file.path(out,'settings.json'),auto_unbox=TRUE,pretty=TRUE)
allstats<-list()
for(chain in seq_len(settings$chains)) {
  set.seed(20261201+chain*1000+as.integer(substr(stage,1,4)))
  basis<-if(chain%%2==1)network.copy(s$nw) else network.initialize(s$meta$n,directed=TRUE,loops=FALSE,multiple=FALSE)
  start_type<-if(chain%%2==1)'observed' else 'empty'
  dir.create(file.path(out,paste0('chain_',chain)),showWarnings=FALSE)
  for(batch in seq_len(ceiling(settings$samples/settings$batch))) {
    count<-min(settings$batch,settings$samples-(batch-1)*settings$batch)
    cat('[MCMC]',stage,mode,'chain',chain,'start',start_type,'batch',batch,'\n');flush.console()
    triadic<-mode=='triadic'
    proposal_formula<-if(triadic)~sparse+.triadic else ~sparse
    proposal_weights<-if(triadic)'default' else 'TNT'
    control<-control.simulate.formula(MCMC.burnin=if(batch==1)settings$burnin else settings$interval,
      MCMC.interval=settings$interval,MCMC.prop=proposal_formula,MCMC.prop.weights=proposal_weights,
      MCMC.maxedges=max(100000,20*network.edgecount(s$nw)))
    simulated<-simulate(s$formula,nsim=count,coef=s$theta,basis=basis,output='edgelist',control=control,simplify=TRUE)
    if(mode=='smoke'){cat('attributes:',names(attributes(simulated)),'\n');str(attributes(simulated),max.level=1)}
    for(j in seq_len(count)) {
      index<-(batch-1)*settings$batch+j
      el<-simulated[[j]]
      if(!is.matrix(el))el<-as.matrix(el)
      el<-el[,1:2,drop=FALSE]
      write.csv(el,file.path(out,paste0('chain_',chain),sprintf('network_%03d.csv',index)),row.names=FALSE)
      nw<-network.initialize(s$meta$n,directed=TRUE,loops=FALSE,multiple=FALSE)
      if(nrow(el))add.edges(nw,el[,1],el[,2])
      formula<-s$formula;formula[[2]]<-as.name('nw');environment(formula)<-environment()
      statistics<-as.numeric(summary(formula))
      row<-data.frame(chain=chain,draw=index,start=start_type,t(statistics),check.names=FALSE)
      names(row)<-c('chain','draw','start',s$meta$terms)
      allstats[[length(allstats)+1]]<-row
      if(j==count)basis<-nw
    }
    write.csv(do.call(rbind,allstats),file.path(out,'network_statistics.csv'),row.names=FALSE)
    rm(simulated);gc(FALSE)
  }
}
write_json(list(stage=stage,mode=mode,completed=TRUE,networks=length(allstats),
                proposal=if(mode=='triadic')'Statnet SPDyad, unconstrained directed no-loop graph on fixed observed nodes' else 'Statnet TNT, unconstrained directed no-loop graph on fixed observed nodes',
                ergm_version=as.character(packageVersion('ergm'))),file.path(out,'simulation_complete.json'),pretty=TRUE,auto_unbox=TRUE)
cat('[DONE]',stage,mode,'networks=',length(allstats),'\n')

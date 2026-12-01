suppressPackageStartupMessages(library(coda))
args<-commandArgs(trailingOnly=TRUE);stage<-args[1];mode<-if(length(args)>1)args[2] else 'final'
dir<-file.path('results/inference',stage,mode)
for(name in c('network_statistics','score_samples')) {
  d<-read.csv(file.path(dir,paste0(name,'.csv')),check.names=FALSE)
  variables<-setdiff(names(d),c('chain','draw','start'))
  rows<-lapply(variables,function(v){
    values<-d[[v]]
    if(var(values)==0)return(data.frame(variable=v,ess=NA_real_,constant=TRUE))
    chains<-lapply(sort(unique(d$chain)),function(c)mcmc(d[d$chain==c,v]))
    value<-tryCatch(as.numeric(effectiveSize(as.mcmc.list(chains))),error=function(e)NA_real_)
    data.frame(variable=v,ess=min(value,length(values)),constant=FALSE)
  })
  write.csv(do.call(rbind,rows),file.path(dir,paste0(name,'_ess.csv')),row.names=FALSE)
}
cat('[DONE] effective sample sizes',stage,mode,'\n')

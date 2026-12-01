source('inference/ergm_runtime.R')
args<-commandArgs(trailingOnly=TRUE)
for(stage in args) {
  s<-load_stage(stage);blob<-s$blob
  observed<-as.numeric(summary(s$formula))
  stopifnot(length(observed)==18)
  error<-max(abs(observed-s$meta$observed_statistics))
  if(error>1e-6)stop(sprintf('%s: sufficient statistic mismatch %.12g',stage,error))
  checks<-read.csv(file.path(s$dir,'toggle_checks.csv'),check.names=FALSE)
  records<-list()
  # Recompute the entire statistic before/after each actual selected dyad toggle.
  for(i in seq_len(nrow(checks))) {
    a<-checks$tail[i];b<-checks$head[i];nw<-network.copy(s$nw)
    id<-get.edgeIDs(nw,v=a,alter=b)
    if(length(id))delete.edges(nw,id)
    f<-s$formula;f[[2]]<-as.name('nw');environment(f)<-environment()
    low<-as.numeric(summary(f));add.edge(nw,a,b);high<-as.numeric(summary(f))
    delta<-high-low
    expected<-as.numeric(checks[i,s$meta$terms])
    e<-max(abs(delta-expected));if(e>1e-6)stop(sprintf('%s dyad %d,%d mismatch %.12g',stage,a,b,e))
    records[[i]]<-data.frame(tail=a,head=b,edge=checks$edge[i],max_abs_error=e)
  }
  output<-file.path('results/inference',stage);dir.create(output,recursive=TRUE,showWarnings=FALSE)
  write.csv(do.call(rbind,records),file.path(output,'statnet_toggle_validation.csv'),row.names=FALSE)
  write_json(list(stage=stage,observed_max_abs_error=error,toggle_checks=nrow(checks),
                 max_toggle_error=max(vapply(records,function(x)x$max_abs_error,numeric(1))),
                 ergm_version=as.character(packageVersion('ergm')),passed=TRUE),
             file.path(output,'statnet_validation.json'),pretty=TRUE,auto_unbox=TRUE)
  cat('[VERIFIED]',stage,'statistic error=',error,'\n');flush.console()
}

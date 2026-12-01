source('inference/ergm_runtime.R')
args<-commandArgs(trailingOnly=TRUE);stage<-args[1]
s<-load_stage(stage);blob<-s$blob
out<-file.path('results/inference',stage,'mcmle');dir.create(out,recursive=TRUE,showWarnings=FALSE)
set.seed(20261201+as.integer(substr(stage,1,4)))
initial<-s$theta;initial[2]<-1.;initial[11]<-0.
write_json(list(initial=initial,reason='tempered starting values for closed-triangle and rare geographic modes; same likelihood and all terms retained'),file.path(out,'starting_values.json'),pretty=TRUE,auto_unbox=TRUE)
control<-control.ergm(init=initial,init.method='zeros',
  MCMC.burnin=1000000,MCMC.interval=10000,MCMC.effectiveSize=NULL,MCMLE.effectiveSize=NULL,MCMC.samplesize=576,
  MCMC.effectiveSize.maxruns=16,MCMLE.samplesize=576,MCMLE.maxit=40,checkpoint=file.path(out,'checkpoint_%03d.RData'),
  MCMC.prop=~sparse+.triadic,MCMC.prop.weights='default',
  MCMC.maxedges=max(100000,20*network.edgecount(s$nw)),
  MCMLE.density.guard=20,parallel=0)
cat('[MCMLE]',stage,'same 18 statistics, initialized at tempered corrected weighted MPLE; unchanged likelihood\n');flush.console()
fit<-tryCatch(ergm(s$formula,estimate='MLE',eval.loglik=FALSE,control=control,verbose=FALSE),error=function(e)e)
if(inherits(fit,'error')) {
  write_json(list(stage=stage,completed=FALSE,error=conditionMessage(fit)),file.path(out,'fit_status.json'),pretty=TRUE,auto_unbox=TRUE)
  stop(conditionMessage(fit))
}
saveRDS(fit,file.path(out,'fit.rds'))
co<-coef(fit);variance<-vcov(fit);se<-sqrt(diag(variance));z<-co/se
write.csv(data.frame(term=s$meta$terms,estimate=unname(co),mcmle_se_candidate=unname(se),wald_z_candidate=unname(z),p_candidate=2*pnorm(-abs(z)),ci95_lower_candidate=unname(co-1.95996398454*se),ci95_upper_candidate=unname(co+1.95996398454*se),formal_inference_released=FALSE),file.path(out,'coefficients.csv'),row.names=FALSE)
write.csv(variance,file.path(out,'covariance.csv'))
if(!is.null(fit$sample))write.csv(as.matrix(fit$sample),file.path(out,'estimation_mcmc_sample.csv'),row.names=FALSE)
capture.output(summary(fit),file=file.path(out,'summary.txt'))
write_json(list(stage=stage,completed=TRUE,failure=fit$failure,iterations=fit$iterations,
                estimate_method=fit$estimate,coef_names=names(co),
                network_inference_status='requires independent post-estimation multi-chain and topology diagnostics'),
           file.path(out,'fit_status.json'),pretty=TRUE,auto_unbox=TRUE,null='null')
cat('[DONE]',stage,'MCMLE fit saved; post-fit diagnostics required\n')

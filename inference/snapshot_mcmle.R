# Record incomplete native optimization as incomplete; checkpoints are not estimates.
suppressPackageStartupMessages(library(jsonlite))
for(stage in c('2016-2018','2019-2021','2022-2024')) {
  out<-file.path('results/inference',stage,'mcmle')
  files<-sort(list.files(out,pattern='^checkpoint_.*[.]RData$',full.names=TRUE))
  if(!length(files))next
  latest<-tail(files,1);e<-new.env();load(latest,envir=e)
  iterations<-as.integer(sub('.*checkpoint_([0-9]+)[.]RData','\\1',latest))
  laststep<-if(length(e$steplen.hist))tail(e$steplen.hist,1) else NA_real_
  status<-list(stage=stage,completed=FALSE,status='stopped_without_convergence',
    reason='Repeated tolerance failures, tiny optimization steps and expanding Monte Carlo sample sizes; this additional attempt was manually stopped after approximately 36 minutes per stage with checkpoints retained. This is not proof that MLE does not exist.',
    stopping_policy='configured maximum 40 iterations; stopped earlier after persistent tolerance failure, not because all 40 iterations were exhausted; actual process elapsed times are in reports/inference/native_stop_audit.json',
    latest_checkpoint=latest,latest_checkpoint_iteration=iterations,
    stored_coefficient_rows=nrow(e$coef.hist),last_adequate=e$last.adequate,
    last_step_length=laststep,current_MCMC_sample_size=e$control$MCMC.samplesize,
    formal_inference_released=FALSE,post_estimation_validation_passed=FALSE)
  path<-file.path(out,'fit_status.json')
  # Do not replace a fit that actually returned a completed status.
  if(file.exists(path)) {
    existing<-fromJSON(path)
    if(isTRUE(existing$completed))next
  }
  write_json(status,path,auto_unbox=TRUE,pretty=TRUE,null='null',na='null')
  co<-tail(e$coef.hist,1)
  write.csv(data.frame(term=colnames(e$coef.hist),optimization_checkpoint_candidate=as.numeric(co),formal_inference_released=FALSE),file.path(out,'incomplete_checkpoint_coefficients.csv'),row.names=FALSE)
  capture.output(str(status),file=file.path(out,'stopping_audit.txt'))
  cat(stage,iterations,'not converged\n')
}

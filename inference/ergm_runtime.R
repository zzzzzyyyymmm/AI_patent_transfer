suppressPackageStartupMessages({library(ergm);library(jsonlite)})
.libPaths(c(normalizePath('R_library'),.libPaths()))
suppressPackageStartupMessages(library(aicov))
load_stage <- function(stage) {
  dir <- file.path('results/inference/inputs',stage)
  meta <- fromJSON(file.path(dir,'metadata.json'))
  nodes <- read.csv(file.path(dir,'nodes.csv'),check.names=FALSE,encoding='UTF-8')
  edges <- as.matrix(read.csv(file.path(dir,'edges.csv')))
  read_binary <- function(name) {
    con<-file(file.path(dir,paste0(name,'.bin')),'rb');on.exit(close(con))
    readBin(con,'double',n=meta$k^2,size=8,endian='little')
  }
  blob<-list(terms=meta$exogenous_terms,inputs=c(meta$n,meta$k,meta$zero_standardized,
       nodes$type_code,nodes$province_code,nodes$out_stock,nodes$in_stock,nodes$active_id,
       read_binary('direct'),read_binary('bridge')))
  nw<-network.initialize(meta$n,directed=TRUE,loops=FALSE,multiple=FALSE)
  add.edges(nw,edges[,1],edges[,2])
  formula<-nw~edges+gwesp(.5,fixed=TRUE,type='OTP')+gwidegree(.5,fixed=TRUE)+gwodegree(.5,fixed=TRUE)+aiexogenous(blob)
  theta<-read.csv(file.path(dir,'theta.csv'),check.names=FALSE)$estimate
  list(nw=nw,formula=formula,theta=theta,meta=meta,nodes=nodes,blob=blob,dir=dir)
}

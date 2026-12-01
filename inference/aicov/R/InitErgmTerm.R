InitErgmTerm.aiexogenous <- function(nw,arglist,...) {
  a <- check.ErgmTerm(nw,arglist,varnames="blob",vartypes="list",defaultvalues=list(NULL),required=TRUE)
  stopifnot(a$blob$inputs[1]==network::network.size(nw),length(a$blob$terms)==14)
  list(name="aiexogenous",pkgname="aicov",coef.names=a$blob$terms,
       inputs=as.double(a$blob$inputs),dependence=FALSE)
}

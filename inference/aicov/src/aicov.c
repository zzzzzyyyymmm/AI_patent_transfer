/* Local term built against the Statnet ergm C API (GPL-3); no model data embedded. */
#include <ergm_changestat.h>
#include <ergm_stubs.c>

C_CHANGESTAT_FN(c_aiexogenous) {
  double *p=INPUT_PARAM;
  int n=(int)p[0], k=(int)p[1];
  int i=tail-1,j=head-1;
  double *type=p+4,*province=type+n,*outs=province+n,*ins=outs+n,*active=ins+n;
  double *direct=active+n,*bridge=direct+(size_t)k*k;
  int ti=(int)type[i],tj=(int)type[j],pi=(int)province[i],pj=(int)province[j];
  int ai=(int)active[i],aj=(int)active[j];
  double x[14];
  x[0]=(ti==1 && tj==2);x[1]=(ti==2 && tj==1);
  x[2]=(ti==1 && tj==3);x[3]=(ti==3 && tj==1);
  x[4]=(ti==2 && tj==3);x[5]=(ti==3 && tj==2);
  x[6]=(pi>0 && pi==pj);x[7]=(pi>0 && pj>0);
  x[8]=outs[i];x[9]=ins[j];x[10]=(ai>0);x[11]=(aj>0);
  if(ai>0 && aj>0) {size_t pos=(size_t)(ai-1)*k+aj-1;x[12]=direct[pos];x[13]=bridge[pos];}
  else {x[12]=p[2];x[13]=p[3];}
  double sign=edgestate?-1.:1.;
  for(int s=0;s<14;s++)CHANGE_STAT[s]=sign*x[s];
}

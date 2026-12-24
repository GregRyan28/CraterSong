#include <stdlib.h>
#include <math.h>
/* same scheme as cratersong/fdtd.py, float, plus energy loss in the crater */
void run(int nz,int nr,int nd,int nt,int ir,const float*bz,const float*br,const float*damp,const float*src,const int*base,float area,float dtKdx,float*out){
 float*p=calloc(nz*nr,4),*vz=calloc((nz+1)*nr,4),*vr=calloc(nz*(nr+1),4);
 float*rp=malloc(nr*4),*rm=malloc(nr*4);
 for(int j=0;j<nr;j++){rp[j]=(j+1.f)/(j+.5f);rm[j]=j/(j+.5f);}
 for(int n=0;n<nt;n++){
  for(int i=0;i<nz;i++){
   float*P=p+i*nr,*V=vr+i*(nr+1);const float*B=br+i*(nr-1);
   if(i<nz-1){float*Z=vz+(i+1)*nr,*Q=P+nr;const float*C=bz+i*nr;for(int j=0;j<nr;j++)Z[j]-=C[j]*(Q[j]-P[j]);}
   for(int j=0;j<nr-1;j++)V[j+1]-=B[j]*(P[j+1]-P[j]);}
  for(int j=0;j<nr;j++)if(base[j])vz[j]=src[n]/area;
  for(int i=0;i<nz;i++){float*P=p+i*nr,*V=vr+i*(nr+1),*Z=vz+i*nr,*Y=Z+nr;const float*D=damp+i*nr;
   for(int j=0;j<nr;j++)P[j]=(P[j]-dtKdx*(Y[j]-Z[j]+rp[j]*V[j+1]-rm[j]*V[j]))*D[j];}
  out[n]=p[nd*nr+ir];}
 free(p);free(vz);free(vr);free(rp);free(rm);}

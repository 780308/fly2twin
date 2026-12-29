#include <cmath>
#include <cstdint>
#include <limits>
struct P {double x,y,z;};
P sub(P a,P b){return {a.x-b.x,a.y-b.y,a.z-b.z};}
P cross(P a,P b){return {a.y*b.z-a.z*b.y,a.z*b.x-a.x*b.z,a.x*b.y-a.y*b.x};}
double dot(P a,P b){return a.x*b.x+a.y*b.y+a.z*b.z;}
extern "C" void hits(const P*v,const uint32_t*f,int n,const P*o,const P*d,int nr,double near,double far,double*out){
  for(int j=0;j<nr;++j){double best=far; int face=-1;double b1=0,b2=0;
    for(int i=0;i<n;++i){const P&a=v[f[3*i]];P e1=sub(v[f[3*i+1]],a),e2=sub(v[f[3*i+2]],a);
      P p=cross(d[j],e2);double det=dot(p,e1);if(std::abs(det)<1e-20)continue;P s=sub(o[j],a);
      double u=dot(s,p)/det;if(u<0||u>1)continue;P q=cross(s,e1);double w=dot(d[j],q)/det;
      if(w<0||u+w>1)continue;double t=dot(q,e2)/det;
      if(t>near&&t<best){best=t;face=i;b1=u;b2=w;}}
    out[4*j]=face;out[4*j+1]=face<0?0:best;out[4*j+2]=b1;out[4*j+3]=b2;
  }
}

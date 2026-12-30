// SI units. One-way screw outlet -> disc. Soft spheres with spin.
#include <bits/stdc++.h>
using namespace std;
struct V{
 double x=0,y=0,z=0;
 V operator+(V b)const{return {x+b.x,y+b.y,z+b.z};}
 V operator-(V b)const{return {x-b.x,y-b.y,z-b.z};}
 V operator*(double a)const{return {x*a,y*a,z*a};}
 double dot(V b)const{return x*b.x+y*b.y+z*b.z;}
 V cross(V b)const{return {y*b.z-z*b.y,z*b.x-x*b.z,x*b.y-y*b.x};}
 double sq()const{return dot(*this);}
};
struct P{V p,v,w,f,t;int id;};
struct Event{double time;P p;};
double d,r,m,I,kn,mu,dt,peak=0,peakPP=0,maxWait=0;bool independent=false;
long long pp=0,wall=0; int nx,ny;vector<int> head,nxt,used;vector<P> b;
void touch(P& a,V n,double ov,V vw={},P* q=nullptr){
 if(ov<=0)return;
 peak=max(peak,ov/d);
 if(q){pp++;peakPP=max(peakPP,ov/d);}else wall++;
 V arm=n*(-r),rel=a.v+a.w.cross(arm)-(q?q->v-q->w.cross(arm):vw);
 double vn=rel.dot(n),me=q?.5*m:m;
 double fn=max(0.,kn*ov-.40*sqrt(kn*me)*vn);
 V slip=rel-n*vn;
 V f=n*fn-slip*min(.35*sqrt(kn*me),mu*fn/sqrt(slip.sq()+1e-20));
 V T=arm.cross(f);a.f=a.f+f;a.t=a.t+T;
 if(q){q->f=q->f-f;q->t=q->t+T;}
}
void pairs(){
 for(int j:used)head[j]=-1;
 used.clear();nxt.resize(b.size());
 for(int i=0;i<(int)b.size();i++){
  auto &a=b[i];a.f={0,0,-9.81*m};a.t={};
  int x=(a.p.x+.34)/d,y=(a.p.y+.19)/d,z=(a.p.z+.15)/d;
  int c=x+nx*(y+ny*z);
  if(independent)continue;
  if(z>=1&&c+nx*ny+nx+1>=(int)head.size()&&a.p.z<20)head.resize(c+2*nx*ny,-1);
  if(x<1||x>=nx-1||y<1||y>=ny-1||z<1||c+nx*ny+nx+1>=(int)head.size())throw runtime_error("outside DEM domain");
  for(int l=-nx*ny;l<=nx*ny;l+=nx*ny)for(int k=-nx;k<=nx;k+=nx)
  for(int h=c+l+k-1;h<=c+l+k+1;h++)for(int j=head[h];j>=0;j=nxt[j]){
   V dv=a.p-b[j].p;double s=dv.sq();
   if(s<d*d){double L=sqrt(s);if(L<1e-10)throw runtime_error("overlap");touch(a,dv*(1/L),d-L,{},&b[j]);}
  }
  nxt[i]=head[c];head[c]=i;used.push_back(c);
 }
}
void step(P &a){
 a.v=a.v+a.f*(dt/m);a.p=a.p+a.v*dt;a.w=a.w+a.t*(dt/I);
 if(!isfinite(a.p.sq())||a.v.sq()>3600)throw runtime_error("unstable DEM");
}
void logp(double t,P a){
 auto [p,v,w,f,tq,id]=a;
 cout<<t<<" "<<id<<" "<<p.x<<" "<<p.y<<" "<<p.z<<" "<<v.x<<" "<<v.y<<" "<<v.z<<" "<<w.x<<" "<<w.y<<" "<<w.z<<"\n";
}
int main(int argc,char**argv){
 if(argc!=24)return 2;
 bool screw=string(argv[1])=="screw";
 independent=string(argv[1])=="independent";
 double rpm=atof(argv[2]),omega=rpm*M_PI/30;int seed=atoi(argv[3]);
 d=atof(argv[4]);r=d/2;m=M_PI*d*d*d/6*atof(argv[5]);I=.4*m*r*r;
 kn=atof(argv[6]);mu=atof(argv[7]);dt=atof(argv[8])*sqrt(m/kn);
 double R=atof(argv[9]),shaft=atof(argv[10]),L=atof(argv[11]),pitch=L/atof(argv[12]),h=pitch/(2*M_PI),th=atof(argv[13]);
 double D=atof(argv[14]),height=atof(argv[15]),offset=atof(argv[16]),z0=atof(argv[17]),bend=atof(argv[18]);
 mt19937 rng(seed);uniform_real_distribution<double> U;
 double phase=U(rng)*2*M_PI;
 nx=int(.55/d)+4;ny=int(.38/d)+4;head.assign(nx*ny*(int(.65/d)+4),-1);
 cout<<setprecision(10);
 int init=0,out=0;
 ofstream snap(string(argv[2])+".snap");snap<<setprecision(12); if(screw){
  // x increases toward outlet; a negative shaft rotation advances the helix.
  auto gap=[&](V p,double t){
   double rr=p.y*p.y+p.z*p.z;
   return remainder(p.x-h*(atan2(p.z,p.y)+omega*t-phase),pitch)/sqrt(1+h*h/rr);
  };
  double s=d*1.025;
  for(double x=-L+r;x<-r;x+=s)for(double y=-R+r;y<R;y+=s)for(double z=-R+r;z<.017;z+=s){
   V p{x,y,z};double rad=hypot(y,z);
   if(rad>shaft+r&&rad<R-r&&abs(gap(p,0))>r+th*.5&&U(rng)>.08)b.push_back({p,{},{},{},{},init++});
  }
  for(int i=0;i*dt<.26;i++){
   double t=i*dt;
   if(i%458==0){snap<<t<<" "<<phase-omega*t<<" "<<out;for(auto &a:b)if(a.id%9==0)snap<<" "<<a.p.x<<" "<<a.p.y<<" "<<a.p.z;snap<<'\n';}pairs();
   for(auto &a:b){
    V p=a.p,vw={0,omega*p.z,-omega*p.y};
    double rr=p.y*p.y+p.z*p.z,rho=sqrt(rr);V u={0,p.y/rho,p.z/rho};
    touch(a,u*(-1),rho+r-R);touch(a,u,shaft+r-rho,vw);touch(a,{1,0,0},r-L-p.x);
    double g=gap(p,t);
    if(abs(g)<r+.5*th){
     V n={1,h*p.z/rr,-h*p.y/rr};
     touch(a,n*(copysign(1.,g)/sqrt(n.sq())),r+.5*th-abs(g),vw);
    }
    step(a);
   }
   b.erase(remove_if(b.begin(),b.end(),[&](P a){if(a.p.x<0)return false;logp(t+dt,a);out++;return true;}),b.end());
  }
 }
 cerr<<init<<" "<<out<<" "<<b.size()<<" "<<pp<<" "<<wall<<" "<<peak<<" "<<peakPP<<" "<<m<<" "<<dt<<"\n";
 return init!=out+int(b.size())||!out;
}

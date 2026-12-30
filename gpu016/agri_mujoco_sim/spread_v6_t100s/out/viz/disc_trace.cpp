// Poly-disperse soft-sphere rotor bed. SI. No wind or flight spacing in the contact stage.
#include <bits/stdc++.h>
using namespace std;
struct V{
 double x=0,y=0,z=0;
 V operator+(V b)const{return {x+b.x,y+b.y,z+b.z};}
 V operator-(V b)const{return {x-b.x,y-b.y,z-b.z};}
 V operator*(double a)const{return {x*a,y*a,z*a};}
 double dot(V b)const{return x*b.x+y*b.y+z*b.z;}
 double sq()const{return dot(*this);}
 V cross(V b)const{return {y*b.z-z*b.y,z*b.x-x*b.z,x*b.y-y*b.x};}
};
struct P{V p,v,w,F,T; double r,m,t; int id,next;};
double peak=0,tc,mu;long long hits=0,pairs=0;
inline void contact(P &a,V n,double h,V wall={},P* b=nullptr){
 if(h<=0)return;
 peak=max(peak,h/(2*a.r));hits++;pairs+=bool(b);
 V arm=n*(-a.r),v=a.v+a.w.cross(arm)-(b?b->v+b->w.cross(n*b->r):wall);
 double vn=v.dot(n), mass=b?a.m*b->m/(a.m+b->m):a.m;
 double fn=max(0.,(mass/tc)*(h/tc-.42*vn)); V tangent=v-n*vn;
 V f=n*fn-tangent*min(.34*mass/tc,mu*fn/sqrt(1e-24+tangent.sq()));
 a.F=a.F+f;a.T=a.T+arm.cross(f);
 if(b){b->F=b->F-f;b->T=b->T+n.cross(f)*(-b->r);}
}
struct Rail{V o,u;double inv;};
int main(int argc,char**argv){
 if(argc!=2)return 2;
 double R,hub,rc,xc,height,th,top,bottom,density,rpm,Q,dt,T,coarse;
 double sizes[4],probs[4];int seed,auger,mat;double shaft,screwR,sd,drop,g;
 if(!(cin>>R>>hub>>rc>>xc>>height>>th>>top>>bottom>>density>>rpm>>Q>>dt>>T>>coarse>>seed>>auger>>tc>>mu>>mat>>shaft>>screwR>>sd>>drop>>g))return 3;
 for(int i=0;i<4;i++)cin>>sizes[i]>>probs[i];
 mt19937_64 rng(seed);uniform_real_distribution<double> U;
 discrete_distribution<int> sz(probs,probs+4);
 vector<array<double,5>> lib;array<double,5> x;
 ifstream input("inlet/"+to_string(mat)+"_"+to_string(auger)+".txt");
 while(input>>x[0]>>x[1]>>x[2]>>x[3]>>x[4])lib.push_back(x);
 if(lib.empty())return 4;
 bool twin=string(argv[1]).find("_twin")!=string::npos;
 double omega=rpm*M_PI/30,phase=U(rng)*2*M_PI;
 vector<Rail> rails;
 for(int j=0;j<3;j++){
  double c=cos(2*M_PI*j/3),s=sin(2*M_PI*j/3);
  auto pt=[&](double x,double y){return V{R*(c*x-s*y),R*(s*x+c*y),0};};
  auto add=[&](V a,V b){rails.push_back({a,b-a,1./(b-a).sq()});};
  add(pt(.17,-.065),pt(.993,-.065)); V p=pt(.17,.065);
  for(auto xy:vector<pair<double,double>>{{.30,.125},{.44,.265},{.57,.29},{.785,.245},{.955,.251}}){
   V q=pt(xy.first,xy.second);add(p,q);p=q;
  }
 }
 ofstream out(string(argv[1])+".csv");out<<setprecision(12)<<"id,t0,t,x,y,z,vx,vy,vz,d,m\n";
 double cell=coarse>0?coarse:sizes[3];int nx=ceil(2*R/cell)+6,sl=nx*nx;
 vector<int> head(sl*int(.32/cell+6),-1),used;
 vector<P> b;
 double last=0;double injected=0,ejected=0,spill=0;int id=0,depart=0;long long retries=0;
 auto key=[&](V p){int i=int((p.x+R)/cell)+3,j=int((p.y+R)/cell)+3,k=int(p.z/cell)+3;
  if(i<1||i>=nx-1||j<1||j>=nx-1||k<1||k>1500)throw runtime_error("domain");
  if((k+2)*sl>int(head.size()))head.resize((k+3)*sl,-1);
  return i+j*nx+k*sl;};
 // insertion is done against this step's linked-cell list, never by displacing a grain.
 ofstream tr(string(argv[1])+".snap"); tr<<setprecision(12); ifstream pick(string(argv[1])+".pick"); set<int> selected;int ix;while(pick>>ix)selected.insert(ix);
 double target=Q*T,nextD=0;
 for(int it=0;it*dt<T+.20;it++){
  double t=it*dt;
  if(b.empty()&&injected>=target)break;
  double c=cos(phase+omega*t),s=sin(phase+omega*t);
  for(int h:used)head[h]=-1;
  used.clear();
  for(int i=0;i<(int)b.size();i++){
   P &a=b[i];a.F={0,0,-g*a.m};a.T={};
   int l=key(a.p);
   for(int z=-sl;z<=sl;z+=sl)for(int y=-nx;y<=nx;y+=nx)
   for(int k=l+z+y-1;k<=l+z+y+1;k++)for(int j=head[k];j>=0;j=b[j].next){
    auto &u=b[j];V d=a.p-u.p;double d2=d.sq(),rr=a.r+u.r;
    if(d2<rr*rr){double len=sqrt(d2);contact(a,d*(1/max(len,1e-13)),rr-len,{},&u);}
   }
   a.next=head[l];head[l]=i;used.push_back(l);
  }
  if(injected<target && injected<=Q*t){
   if(!nextD)nextD=coarse>0?coarse:sizes[sz(rng)];
   double r=nextD/2,m=density*M_PI*nextD*nextD*nextD/6;
   for(int attempt=0;attempt<100;attempt++){
    auto w=lib[rng()%lib.size()];
    double phi=atan2(w[1],w[0])+(.5-U(rng))*.18;
    if(twin && U(rng)<.5)phi+=M_PI;
    double u=clamp((hypot(w[0],w[1])-shaft-sd/2)/(screwR-shaft-sd)+.07*(U(rng)-.5),.0,1.);
    double rad=(hub+r+.0001)+(rc-hub-2*r-.0002)*u;
    if(attempt>=8){ // saturated locally: allow redistribution in open area
     phi=U(rng)*2*M_PI;
     double l=hub+r+.0001,h=rc-r-.0001;
     rad=sqrt(l*l+U(rng)*(h*h-l*l));
    }
    V p={xc+rad*cos(phi),rad*sin(phi),top};
    if(hypot(p.x,p.y)<hub+r)continue;
    int l=key(p);bool ok=true;
    for(int z=-sl;z<=sl&&ok;z+=sl)for(int y=-nx;y<=nx&&ok;y+=nx)
    for(int k=l+z+y-1;k<=l+z+y+1&&ok;k++)for(int j=head[k];j>=0;j=b[j].next)
     if((b[j].p-p).sq()<pow(b[j].r+r,2)){ok=false;break;}
    if(!ok){retries++;continue;}
    V v={w[2],w[3],-sqrt(w[4]*w[4]+2*g*drop)};
    b.push_back({p,v,{},{0,0,-g*m},{},r,m,t,id++,-1});injected+=m;last=t;nextD=0;break;
   }
  }
  for(auto &a:b){
   V p=a.p,vw={-omega*p.y,omega*p.x,0};
   contact(a,{0,0,1},a.r-p.z,vw);
   if(p.x*p.x+p.y*p.y<(hub+a.r)*(hub+a.r)){
    double L=hypot(p.x,p.y);contact(a,{p.x/L,p.y/L,0},hub+a.r-L,vw);
   }
   if(p.z>bottom-a.r){
    double X=p.x-xc,rr=sqrt(X*X+p.y*p.y);
    if(abs(rr-rc)<a.r){
     double q=(rr-rc)/rr;V n={q*X,q*p.y,min(0.,p.z-bottom)};
     double L=sqrt(n.sq());if(L<a.r)contact(a,n*(1/max(L,1e-12)),a.r-L);
    }
   }
   if(p.z<height+a.r+th/2){
    V q={c*p.x+s*p.y,c*p.y-s*p.x,0},dv;
    double best=(a.r+th/2)*(a.r+th/2);bool found=false;
    for(auto &seg:rails){
     V base=q-seg.o;double t=clamp(base.dot(seg.u)*seg.inv,0.,1.);
     V v=base-seg.u*t; v.z=max(0.,p.z-height);
     if(v.sq()<best){found=true;best=v.sq();dv=v;}
    }
    if(found){double L=sqrt(best);V n={c*dv.x-s*dv.y,s*dv.x+c*dv.y,dv.z};
     contact(a,n*(1/max(L,1e-13)),a.r+th/2-L,vw);}
   }
   a.v=a.v+a.F*(dt/a.m);a.p=a.p+a.v*dt;
   a.w=a.w+a.T*(dt/(.4*a.m*a.r*a.r));
  }
  for(int i=int(b.size())-1;i>=0;i--){
   auto &a=b[i];auto p=a.p;
   if(!(a.v.sq()<3600))throw runtime_error("unstable");
   if(p.x*p.x+p.y*p.y<R*R)continue;
   out<<a.id<<','<<a.t<<','<<t+dt<<','<<p.x<<','<<p.y<<','<<p.z<<','<<a.v.x<<','<<a.v.y<<','<<a.v.z<<','<<2*a.r<<','<<a.m<<'\n';
   ejected+=a.m;depart++;b[i]=b.back();b.pop_back();
  }
  if(it%571==0){tr<<t+dt<<' '<<phase+omega*(t+dt);for(auto &a:b)if(selected.count(a.id))tr<<' '<<a.p.x<<' '<<-a.p.y<<' '<<a.p.z<<' '<<a.r*2000;tr<<'\n';}
 }
 for(auto &a:b)spill+=a.m;
 double err=abs(injected-ejected-spill);
 cerr<<setprecision(12)<<id<<" "<<depart<<" "<<b.size()<<" "<<injected<<" "<<ejected<<" "<<spill<<" "<<err<<" "<<peak<<" "<<pairs<<" "<<retries<<" "<<target<<" "<<last<<"\n";
 if(err>1e-8||injected<target||id!=depart+(int)b.size()||depart<25)return 6;
}

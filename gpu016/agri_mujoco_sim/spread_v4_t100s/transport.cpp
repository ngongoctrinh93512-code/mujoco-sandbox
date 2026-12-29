#include <cmath>
#include <algorithm>
using namespace std;
// World axes along pass, left, up. For batch inference, one row per particle.
extern "C" void transport(int n,const double* a,double* out,double dt){
 for(int j=0;j<n;j++,a+=18,out+=6){
  double H=a[0],v=a[1],wx=a[2],wy=a[3],dp=a[4],rho=a[5],dw=a[6],x=a[7],y=a[8],z=H+a[9],vx=v+a[10],vy=a[11],vz=a[12],ux=a[13],uy=a[14],stop=a[15],up=a[16],mass=a[17];
  auto prof=[](double z){return clamp(log(max(z,.075)/.05)/log(40.),.15,2.2);};
  double ax=wx*prof(H)-v,ay=wy*prof(H),vh=sqrt(mass*9.81/(2*1.225*6.514)),w0=1.75*vh/sqrt(1+(ax*ax+ay*ay)/(vh*vh));
  double t=0;vz+=up;
  for(;z>0&&t<stop-1e-8;){
   double h=min(dt,stop-t),dz=max(0.,H+t*up-z),rj=1.44+.16*dz,dx=x-v*t-dz*(-ux+.55*ax/w0),dy=y-dz*(-uy+.55*ay/w0);
   double r=sqrt(dx*dx+dy*dy),q=r/rj,ge=min(1.,max(.02,z)/1.656),k=w0*dw*pow(1.44/rj,1.05);
   double wall=.65*k*(1-ge)*exp(-.55*q*q)/rj;
   double az=k*(-exp(-1.35*q*q)*sqrt(ge)+.14*exp(-4*(q-1.38)*(q-1.38))*(1-.5*ge));
   double rx=vx-wx*prof(z)-wall*dx,ry=vy-wy*prof(z)-wall*dy,rz=vz-az;
   double sp=sqrt(rx*rx+ry*ry+rz*rz),re=max(.001,1.225*sp*dp/1.81e-5),cd=re<1000?24*(1+.15*pow(re,.687))/re:.44;
   double drag=.75*1.225*cd*sp/(rho*dp);
   vx-=h*drag*rx;vy-=h*drag*ry;vz-=h*(9.81+drag*rz);
   if(z+h*vz<0)h=-z/vz;
   x+=vx*h;y+=vy*h;z+=vz*h;t+=h;if(z<1e-9)break;
  }
  out[0]=x;out[1]=y;out[2]=t;out[3]=z;out[4]=vx;out[5]=vz;
 }
}

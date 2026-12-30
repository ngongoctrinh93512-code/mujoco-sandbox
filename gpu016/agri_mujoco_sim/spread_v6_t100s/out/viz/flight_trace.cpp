#include <cmath>
#include <algorithm>
#include <vector>
#include <mujoco/mujoco.h>

// m,d describe the level-flight carrier. Ground is flat in this local frame.
// The rotor wake is an assumed smooth, decaying plume, not CFD.
extern "C" int fly(mjModel* m, mjData* d, int n, const double* p, double* result,
                   double rho, double wx, double wy, double eta, double restitution, double wake,double* pos,int stride,double* stop_time) {
    const double dt=m->opt.timestep, g=-m->opt.gravity[2], H=d->qpos[2];
    const int steps=static_cast<int>(8.0/dt);
    const double speed=d->qvel[0];
    std::vector<double> carrier(steps), wind(12001);
    for(int j=0;j<steps;j++){
        carrier[j]=d->qpos[0];
        mj_step(m,d);
    }
    if(std::abs(d->qpos[2]-H)>1e-7) return -2;
    for(int j=0;j<=12000;j++)wind[j]=std::pow(std::max(.05,.005*j)/10.,.18);
    for(int i=0;i<n;i++,p+=7,result+=5){
        double x=p[0], y=p[1], z=H+p[2], vx=speed+eta*p[3],vy=eta*p[4],vz=p[5];
        const double diam=p[6], k=.75*1.225/(rho*diam);
        int hops=0, j;
        for(j=0;j<steps;j++){
            if(j%10==0){double* vec=pos+3*(i*stride+j/10);vec[0]=x;vec[1]=-y;vec[2]=z;}
            double w=wind[std::clamp(int(z*200),0,12000)];
            double dx=x-carrier[j], drop=std::max(0.,H-z), r=1.3+.12*drop;
            double a=(dx*dx+y*y)/(r*r);
            double down=wake/((1.+a)*(1.+a)*(1.+.15*drop));
            double u=vx-w*wx,v=vy+w*wy,s=vz+down;
            double V=std::sqrt(u*u+v*v+s*s),Re=std::max(.001,1.225*diam*V/1.81e-5);
            double cd=Re>1000?.44:(24./Re)*(1.+.15*std::pow(Re,.687));
            double drag=k*cd*V;
            vx-=drag*u*dt;vy-=drag*v*dt;vz-=(g+drag*s)*dt;
            double h=(z+vz*dt<=0)?-z/vz:dt;
            x+=vx*h;y+=vy*h;z+=vz*h;
            if(h<dt||z<=0){
                if(hops==0){result[2]=x;result[3]=-y;result[4]=j*dt+h;}
                if(restitution>0 && hops++==0 && -vz>.4){
                    z=0;vx*=.24;vy*=.24;vz*=-restitution;continue;
                }
                double roll=restitution>0?.12:0;
                double stop=roll*roll*std::hypot(vx,vy)/(2*.42*g);
                stop_time[i]=j*dt+h;result[0]=x+stop*vx;result[1]=-y-stop*vy;
                break;
            }
        }
        if(j==steps)return -1;
    }
    return steps;
}

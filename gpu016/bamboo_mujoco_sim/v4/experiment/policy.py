"""Experimental terrain tracking. Source of feedback is the simulated craft, never the reference trace."""
import math
from src.control.mission_fsm import MissionRunner

class ContourRunner(MissionRunner):
    # Soft target below the reporting threshold. Never modify simulated positions.
    target_agl = 34.
    def _corridor_altitude(self,x,y,dir_xy,extra_guard=0.):
        xyz=self.data.qpos[self.uav_qpos_adr:self.uav_qpos_adr+3]
        ground=self._ground_z(*xyz[:2])
        endpoint=self.pad_B_pos if dir_xy[0]>0 else self.pad_A_pos
        remaining=math.dist(endpoint[:2],xyz[:2])
        zmax=ground
        limit=self.config.cruise_speed_ms
        # Re-evaluate the slope envelope at 10Hz; leave vertical escape and payload guards intact.
        if self.data.time >= getattr(self,'_next_probe',0):
            self._next_probe=self.data.time+.1
            for r in (10.,20.,30.,45.,60.,75.):
                s=min(r,remaining)
                dz=self._ground_z(xyz[0]+s*dir_xy[0],xyz[1]+s*dir_xy[1])-ground
                # Nominal climb 7.5, descent 4 m/s. Slow before a steep drop/rise.
                if dz < -1:
                    limit=min(limit,3.55*s/max(1.,-dz+max(0.,xyz[2]-ground-25.)*.25))
                elif dz > 1:
                    limit=min(limit,6.7*s/dz)
                if s>=remaining:break
            self._probe_speed=max(2.,limit)
        look=super()._corridor_altitude(x,y,dir_xy,extra_guard)
        return max(extra_guard,min(look,ground+self.target_agl))
    def _advance_pos_vel(self,pos,vel,target_pos,max_speed_xy,*args,**kwargs):
        if kwargs.get('rem_path_m') is not None:
            max_speed_xy=min(max_speed_xy,self._probe_speed)
        return super()._advance_pos_vel(pos,vel,target_pos,max_speed_xy,*args,**kwargs)

class Bare30Runner(ContourRunner):
    """Bare-ground scenario, no clipping of measured state or elevations.
    3 m/s is a sensitivity assumption for both directions, not a T100S hoist rating.
    """
    target_agl=25.
    def _corridor_altitude(self,x,y,dir_xy,extra_guard=0.):
        xyz=self.data.qpos[self.uav_qpos_adr:self.uav_qpos_adr+3]
        ground=self._ground_z(*xyz[:2])
        endpoint=self.pad_B_pos if dir_xy[0]>0 else self.pad_A_pos
        remaining=math.dist(endpoint[:2],xyz[:2])
        if self.data.time>=getattr(self,'_next_probe',0.):
            self._next_probe=self.data.time+.1
            limit=self.config.cruise_speed_ms
            for r in (7.,14.,21.,30.,42.,56.,70.):
                s=min(r,remaining)
                dz=self._ground_z(xyz[0]+s*dir_xy[0],xyz[1]+s*dir_xy[1])-ground
                if abs(dz)>1:
                    limit=min(limit,2.8*s/abs(dz))
                if s>=remaining:break
            self._probe_speed=max(1.,limit)
        look=MissionRunner._corridor_altitude(self,x,y,dir_xy,extra_guard)
        return max(extra_guard,min(look,ground+self.target_agl))
    def _advance_pos_vel(self,pos,vel,target_pos,max_speed_xy,acc,dec,vz_min,vz_max,az,*args,**kwargs):
        return super()._advance_pos_vel(pos,vel,target_pos,max_speed_xy,acc,dec,max(vz_min,-3.),min(vz_max,3.),az,*args,**kwargs)

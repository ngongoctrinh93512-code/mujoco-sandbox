"""Only the disc is replaced. Use V4's own parcel integration after first exit."""
from pathlib import Path
import sys
import numpy as np
from ballistic_kernel import GranuleCloud3D

sys.path.append(str(Path(__file__).resolve().parents[3]/"lammps_lab"))
from t100s_rotor.coaxial.paired import select, load


class CoaxialCloud(GranuleCloud3D):
    def __init__(self, cfg, dt, mode):
        if mode not in ("on", "off"):
            raise ValueError("Expected v4, on or off")
        self.mode, self.dt = mode, dt
        super().__init__(cfg)

    def reset(self, seed=None):
        super().reset(seed)
        self.tick = 0
        self.queue = {}
        self.pending_kg = self.top_kg = self.retained_kg = 0.
        self.approx_kg = 0.
        self.sample = np.random.default_rng([self.cfg.seed,32])

    @property
    def unresolved_kg(self):
        return self.pending_kg+self.top_kg+self.retained_kg

    def emit_from_uav(self, discharged_kg, emitter_pos_world, uav_vel_world,
                      uav_R, disc_rpm, n_parcels=None):
        if (self.cfg.d_p_std_m!=0 or self.cfg.d_p_mean_m!=.0025 or self.cfg.rho_fert!=1600.):
            raise ValueError("The paired tables require the V4 reference granule, 2.5 mm and 1600 kg/m3")
        if discharged_kg>1e-9:
            flow = discharged_kg/self.dt
            rpm,rate = select(disc_rpm,flow)
            events,top,retained = load(rpm,rate,self.mode)
            if abs(rpm-disc_rpm)>1. or abs(flow-rate)>.001:
                self.approx_kg += discharged_kg
            self.top_kg += discharged_kg*top
            self.retained_kg += discharged_kg*retained
            leaving = discharged_kg*(1.-top-retained)
            n = int(n_parcels or self.cfg.parcels_per_step)
            subset = events[self.sample.choice(len(events),n,replace=n>len(events))]
            # V3.4 residence time, quantized to the unchanged V4 control clock.
            steps = np.floor((subset[:,3]-subset[:,2])/self.dt+self.sample.random(n)).astype(int)
            for lag in np.unique(steps):
                self.queue.setdefault(self.tick+lag,[]).append((subset[steps==lag],leaving/n))
            self.pending_kg += leaving
        due = self.queue.pop(self.tick,[])
        self.tick += 1
        if not due:
            return 0
        rows = np.vstack([r for r,_ in due])
        mass = np.concatenate([np.full(len(r),w) for r,w in due])
        self.append_exits(rows,mass,emitter_pos_world,uav_vel_world,uav_R)
        self.pending_kg = self.pending_kg-mass.sum() if self.queue else 0.
        return len(rows)

    def append_exits(self, rows, mass, emitter_pos_world, uav_vel_world, uav_R):
        # The joint DEM position and velocity already include disc motion.
        # Use original azimuth, zero installation yaw, and only one attitude transform.
        pos = rows[:,4:7] @ uav_R.T + emitter_pos_world
        vel = rows[:,7:10] @ uav_R.T + uav_vel_world
        self.pos = np.vstack((self.pos,pos))
        self.vel = np.vstack((self.vel,vel))
        self.mass = np.r_[self.mass,mass]
        self.age = np.r_[self.age,np.zeros(len(rows))]
        self.d_p = np.r_[self.d_p,np.full(len(rows),self.cfg.d_p_mean_m)]
        self.total_emitted_kg += mass.sum()

"""Couple the archived T100S rim samples to the live aircraft pose."""
import numpy as np

from model_ab.ballistic_kernel import GranuleCloud3D
from .geometry import CFG
from .library import load, nearest


def project(c, s, values, radius, center, velocity, rotation):
    """Map signed rim-local DEM vectors into world coordinates once."""
    radial, tangent, up, height = values.T
    body_pos = np.column_stack((radius * c, radius * s, height))
    body_vel = np.column_stack((radial * c - tangent * s,
                                radial * s + tangent * c, up))
    return body_pos @ rotation.T + center, body_vel @ rotation.T + velocity


class RotorCloud(GranuleCloud3D):
    def __init__(self, cfg, control_dt, sign):
        if (cfg.d_p_std_m != 0 or cfg.disc_R != CFG["reference_radius_m"]
                or cfg.d_p_mean_m != CFG["granule_m"] or cfg.rho_fert != CFG["density"]):
            raise ValueError("Aircraft and archived rotor geometry or material differ")
        if sign not in (-1, 1) or not np.isfinite(control_dt) or control_dt <= 0:
            raise ValueError("Invalid rotor direction or control interval")
        self.control_dt, self.sign = control_dt, sign
        super().__init__(cfg)

    def reset(self, seed=None):
        super().reset(seed)
        self.batches = []
        self.top_removed_kg = 0.
        self.retained_kg = 0.
        # Separate stream preserves the A+B azimuth sequence for paired flights.
        self._sample_rng = np.random.default_rng([self.cfg.seed, 32])

    def emit_from_uav(self, discharged_kg, emitter_pos_world, uav_vel_world,
                      uav_R, disc_rpm, n_parcels=None):
        if discharged_kg <= 1e-9:
            return 0
        flow = discharged_kg / self.control_dt
        if disc_rpm == 0:
            # The library contains no release model for a stationary plate.
            rpm, rate, clipped, missing, removed = 0, 0., True, 1., 0.
        else:
            (rpm, rate), clipped = nearest(disc_rpm, flow)
            values, missing, removed = load(self.sign * rpm, rate)
        top = discharged_kg * removed
        pending = discharged_kg * missing + top
        emitted = discharged_kg - pending
        if emitted <= 1e-9:
            pending, emitted = discharged_kg, 0.
        self.unresolved_kg += pending
        self.top_removed_kg += top
        self.retained_kg += pending - top
        self.batches.append(dict(engine="LAMMPS", batch=len(self.batches), rpm=disc_rpm, flow_kg_s=flow,
                                 sample_signed_rpm=self.sign * rpm, sample_flow_kg_s=rate,
                                 clipped=int(clipped), discharged_kg=discharged_kg,
                                 emitted_kg=emitted, top_removed_kg=top, retained_kg=pending-top))
        if emitted == 0:
            return 0
        # Reuse A+B parcel weights and random azimuths. Both initial position and
        # velocity are replaced before integration, so eta adds no second impulse.
        n = super().emit_from_uav(emitted, emitter_pos_world, uav_vel_world,
                                  uav_R, disc_rpm, n_parcels)
        rim = (self.pos[-n:] - emitter_pos_world) @ uav_R
        c, s = rim[:, 0] / self.cfg.disc_R, rim[:, 1] / self.cfg.disc_R
        selected = self._sample_rng.choice(len(values), n, replace=n > len(values))
        self.pos[-n:], self.vel[-n:] = project(
            c, s, values[selected], self.cfg.disc_R, emitter_pos_world, uav_vel_world, uav_R)
        return n

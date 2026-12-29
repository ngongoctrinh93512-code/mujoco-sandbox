"""Ablate 75% of the delayed branch, preserving damping and the DC gain."""
patch="""    put('            _az_climb = 0.65 if self.calibrate_cable_dynamics else 4.0','''            if not hasattr(self,'control112'):
                ctrl112=self._antiswing
                assert ctrl112.control_mode=='anti_swing' and self._is_loaded
                w112=ctrl112.zvd_weights
                new112=(.75+.25*w112[0],.25*w112[1],.25*w112[2])
                assert abs(sum(new112)-1.)<1.e-10
                self.control112=[self._t_s,list(w112),list(new112),list(ctrl112.zvd_delays)]
                ctrl112.zvd_weights=new112
            _az_climb = 0.65 if self.calibrate_cable_dynamics else 4.0''')
"""

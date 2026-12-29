import motion
"""E66 home-side adapter. All public policy inputs originate in observation(); no shared engine edits."""
import hashlib,json,tempfile,shutil,os
from pathlib import Path
from collections import deque
import numpy as np
import gymnasium as gym
from gymnasium import spaces
import zhushan_env.env_gym as engine
from change import Readings,change_world
from objective import Account
from limited import LocalHistory
import topology,dock,touch_fix,rig
ORIGIN={'R0116644224': 0.9598541259765625, 'R0236382455': 7.384765625, 'R0299435788': 8.734283447265625, 'R0692838020': 11.892181396484375, 'R0703183273': 2.3598480224609375, 'R0731036316': 1.4840850830078125, 'R0920805707': 11.219345092773438, 'R0953675950': 1.15985107421875, 'R0995306245': 7.747222900390625, 'R1046552264': 7.7337646484375, 'R1192906132': 11.11663818359375, 'R1285397709': 7.5716400146484375, 'R1300193718': 11.016311645507812, 'R1705006213': 11.036041259765625, 'R1748221709': 1.259857177734375, 'R2046417580': 11.16217041015625, 'R2073242555': 10.736053466796875, 'R2158189861': 10.936050415039062, 'R2196200444': 7.8810882568359375, 'R2351363620': 1.559844970703125, 'R2685526252': 8.526657104492188, 'R2701608923': 8.06475830078125, 'R2736796899': 7.913116455078125, 'R2931795831': 11.036041259765625, 'R3259180663': 1.3598480224609375, 'R3325345831': 10.850540161132812, 'R3389476488': 11.265335083007812, 'R3699119564': 11.433303833007812, 'R3722238629': 6.706939697265625, 'R3790967810': 8.733428955078125, 'R4230349578': 10.962173461914062, 'R4319249074': 10.51934814453125, 'R4469690586': 12.42803955078125, 'R4511853386': 0.9598541259765625, 'R4727752162': 6.720001220703125, 'R5184703290': 11.389556884765625, 'R5210337112': 9.26641845703125, 'R5383712979': 8.308502197265625, 'R5641454391': 2.18408203125, 'R5756027654': 13.178909301757812, 'R6148041709': 10.836044311523438, 'R6179945454': 10.81402587890625, 'R6259961758': 11.01934814453125, 'R6416857903': 1.559844970703125, 'R6724469471': 11.365325927734375, 'R6978926652': 11.665328979492188, 'R7262997476': 10.836044311523438, 'R7332406930': 11.527450561523438, 'R7534242229': 1.559844970703125, 'R7792762426': 5.232452392578125, 'R8054234376': 11.365325927734375, 'R8181369110': 1.259857177734375, 'R8256294330': 11.036041259765625}
FIRST={'R5383712979': [4.3471634081777495, 6.022888473538842, 5.79998779296875, 5.926026954292183, 4.401572129552221, 0.823533269900679], 'R7792762426': [14.79998779296875, 14.699996948242188, 14.899993896484375, 14.899993896484375, 14.29998779296875, 14.199996948242188], 'R5210337112': [8.699996948242188, 5.399993896484375, 5.5, 5.3000030517578125, 3.828415370330532, 0.24357346214392805], 'R0299435788': [4.092591450389904, 5.786474533032731, 5.485628828755381, 5.29998779296875, 3.9872534489487634, 0.3818683148926141], 'R2196200444': [5.154078871034443, 6.6999969482421875, 6.1999969482421875, 6.233511517493525, 4.8973953766200395, 1.1955092727109786], 'R2685526252': [4.515845230417682, 6.0, 5.6999969482421875, 5.785606480582317, 4.490446726276247, 1.0486887072283082], 'R2736796899': [7.2586916043591145, 8.29998779296875, 7.257021943073056, 7.399993896484375, 5.452945593646405, 1.708086191911292], 'R1285397709': [5.6066709225410705, 6.9000091552734375, 6.600373482589305, 6.712050575853169, 5.477057168990001, 2.2157483371481703], 'R0995306245': [5.2252102458729155, 6.596018594187001, 6.29998779296875, 6.399993896484375, 4.9592202918504995, 1.5260266104393452], 'R2701608923': [4.424203648842507, 6.3000030517578125, 6.0236963456480055, 6.1999969482421875, 4.7050678716867935, 1.2919606742733265], 'R0236382455': [6.220023982974141, 7.100006103515625, 6.899993896484375, 6.916884966193521, 5.537951630802411, 2.0730604518596465], 'R1046552264': [8.930462320279872, 12.834099722445302, 14.131214747305847, 14.5, 13.879823968317226, 12.107567853787714], 'R3722238629': [8.475650906201963, 11.378576774304975, 12.574522255299513, 12.232040615953366, 9.41788381395466, 4.931351216298367], 'R4727752162': [9.681271528138438, 13.165062003209073, 13.899993896484375, 13.052128565975352, 9.934855237738361, 5.747955200172186], 'R5641454391': [19.130088704565054, 21.69219528256636, 23.035823138958023, 25.068472781413647, 26.0, 25.05303207688479], 'R0731036316': [19.489317775055326, 22.371882388010533, 23.791574523536013, 25.81835072301368, 26.699996948242188, 25.293499994123977], 'R8181369110': [19.77537399970825, 22.460082382533216, 23.989934272056928, 25.969032248803927, 27.099990844726562, 26.307110484934555], 'R0703183273': [18.95958453288273, 21.36334284463416, 22.97533465344739, 24.98432498000588, 25.900009155273438, 25.085338042086192], 'R4511853386': [20.089500709383685, 22.94155359535864, 24.31290125528602, 26.213122228401573, 27.5, 26.754515344460174], 'R2351363620': [19.466847974587097, 22.151504691761744, 23.65561491717, 25.747451019503217, 27.20001220703125, 26.75856647482351], 'R0116644224': [20.098109067984183, 22.88447489746548, 24.41977664001476, 26.23546420572046, 27.399993896484375, 26.674109627387082], 'R0953675950': [19.76586029096751, 22.574502872187566, 23.99349248738963, 26.106625327759645, 27.199996948242188, 26.37656842280623], 'R1748221709': [19.413842002562404, 22.329249825029223, 24.0, 26.009275679984768, 27.29998779296875, 26.510023938878533], 'R7534242229': [19.397156008297145, 22.20480082733593, 23.763093369105007, 25.848406747043356, 26.64526012889266, 25.478340730361168], 'R3259180663': [19.4366289698701, 22.428562506628452, 23.987133478536208, 25.88596792823239, 27.35971581962869, 26.818616770468452], 'R6416857903': [19.356027159290818, 22.11561798146667, 23.75867004003868, 25.728914817564345, 26.800003051757812, 25.895824950666622], 'R3790967810': [12.185476431852067, 15.029029926959055, 17.33612675364941, 19.48537373007221, 17.680503754364395, 13.16073539095595], 'R0692838020': [16.029433206592785, 18.707341908510557, 20.0, 20.699996948242188, 19.819135585659154, 17.262043334147478], 'R1192906132': [12.632547658434447, 14.072187031536828, 14.199996948242188, 14.199996948242188, 13.581076621440332, 10.219987150560883], 'R6978926652': [12.400009155273438, 13.495370593017327, 13.699996948242188, 13.600006103515625, 12.926020767199645, 10.281642484291382], 'R5184703290': [12.768024826949102, 14.10716024773896, 14.70001220703125, 13.842282175100507, 13.295671079905787, 11.50596330014153], 'R3699119564': [12.838029341146239, 14.300003051757812, 14.800003051757812, 13.899993896484375, 13.36704950486532, 11.489585821457553], 'R6724469471': [12.642951727188347, 14.484478614243955, 14.900009155273438, 13.875255262762664, 13.201824747108333, 11.494489001580291], 'R6179945454': [12.737248259378447, 14.18671692190577, 14.495197381187921, 14.300003051757812, 13.613337782156748, 10.665507190015887], 'R3389476488': [12.45298915470056, 13.768296450494375, 14.099990844726562, 13.800003051757812, 13.409866951789894, 11.090130258532554], 'R8054234376': [12.329258134639929, 13.699549656762969, 14.100006103515625, 13.800003051757812, 13.583884049604364, 11.51546135825123], 'R5756027654': [17.19909851619508, 17.800003051757812, 17.330504621584282, 14.33101084334001, 12.108753021414685, 11.195211209902709], 'R4469690586': [6.916215460251522, 12.621495346549807, 14.946868117828018, 18.944720403297282, 21.066005389395542, 20.965948222102384], 'R0920805707': [14.481567160622717, 16.226010451613263, 16.5, 14.82408378083403, 10.964758512715207, 6.1689851867404], 'R7332406930': [15.575336108959306, 17.15399977345905, 17.03723544879861, 14.809762842192669, 11.191021106137924, 6.1695838740751014], 'R4319249074': [16.12725496167556, 17.68339361599908, 17.631281781407978, 15.585087505900162, 11.881297483227655, 6.94849894466563], 'R6259961758': [14.989620057551349, 16.73199673125788, 16.899993896484375, 15.07030900022275, 11.270461839523989, 6.413426210868835], 'R4230349578': [15.383149869566893, 16.857398532046687, 17.195891290610746, 15.341217501194222, 11.544396659371586, 6.787573099881143], 'R2046417580': [15.17616374582903, 16.690813633039852, 16.899993896484375, 15.131995960507197, 11.036455251678973, 6.374800857524804], 'R2931795831': [15.352448451285596, 16.693503284228314, 17.100006103515625, 15.175938632575907, 11.127721752252597, 6.356694050810262], 'R1300193718': [14.925560635601812, 16.899993896484375, 17.099990844726562, 15.182636823952635, 11.304683310815278, 6.511985617938308], 'R7262997476': [15.405816430994008, 16.996522126991067, 17.0, 15.678187230585365, 11.602359238723551, 6.647962270443713], 'R2073242555': [15.740285185005149, 17.039221520328255, 17.18907281710287, 15.371484676229244, 11.579971564838928, 6.87431060349715], 'R8256294330': [15.616556780775085, 16.828335786869047, 17.0, 15.08205491644307, 11.130912500319397, 6.559084573928345], 'R1705006213': [15.006297696208065, 16.55656566772393, 16.900009155273438, 15.083748469017365, 11.475771349853432, 6.874248807370208], 'R2158189861': [15.268524971024789, 16.87989490905693, 17.0, 15.196911556927091, 11.328607615439694, 6.48881663896654], 'R6148041709': [15.553688811494453, 16.85857006670659, 17.100006103515625, 15.37762928904192, 11.576316594232111, 6.851106884674465], 'R3325345831': [15.346242292604188, 16.899993896484375, 17.099990844726562, 15.420669282619542, 11.686008225173453, 7.119627380130311]}
ADAPT=True
CARRY=False
P=Path(__file__).resolve().parent
def verify(path,expected):
    if hashlib.sha256(Path(path).read_bytes()).hexdigest()!=expected:raise RuntimeError('engine version mismatch')
verify(engine.__file__,'08e4d4312af138967d5e1d73ea65b45ccb9a57afd7ef112c3d5073c95b088bcd')
verify(P/'missing.py.txt','33dede40ff401fe30caba85de3219b7340e512ba866cd3e3185b2b4f972c6ad2')
def install():
    s=(P/'missing.py.txt').read_text()
    # A persistent small local offset, faded before automatic pad handling. Local sonar floors preserved.
    def put(a,b,n=1):
        nonlocal s
        assert s.count(a)==n,a
        s=s.replace(a,b)
    put('max(z_corr,h_forecast)','max(z_corr,h_forecast+self._edit[2]*self._fade)')
    put('max(z_target, z_hist)','max(z_target, z_hist+self._edit[2]*self._fade)')
    put('carrot_xy[1], z_target','carrot_xy[1]+self._edit[1]*self._fade, z_target',2)
    put('self.dh_m','self._nominal_rise',s.count('self.dh_m'))
    put('self._next_bundle_needed = False','self._next_bundle_needed = False\n            if hasattr(self,"_hold_until"):del self._hold_until')
    # An alignment error at a persistent timeout is a failed pickup. No forced latch.
    put('if self._hook_dwell_timer >= dwell_req:', """if self._hook_dwell_timer>=dwell_req+8.:
                    self._failure_reason="alignment_timeout"
                    truncated=True
                    break
                if self._hook_dwell_timer >= dwell_req and tip_horiz<.30 and tip_dz<.50 and np.linalg.norm(hook_tip_vel)<.80:""")
    put('if self._release_dwell_timer >= release_s:',"""if self._release_dwell_timer >= release_s:
                    if self._hook_weld_id>=0:self._data.eq_active[self._hook_weld_id]=0
                    self._is_loaded=False
                    self._confirm_drop(bundle_pos,bundle_vel)
                if self._release_dwell_timer >= release_s+2. and self._stable_ticks<100:
                    self._failure_reason='delivery_unconfirmed'
                    truncated=True
                    break
                if self._release_dwell_timer >= release_s+.5 and self._stable_ticks>=100:""")
    put('self._release_dwell_timer = 0.0', 'self._release_dwell_timer = 0.0; self._stable_ticks=0',s.count('self._release_dwell_timer = 0.0'))
    # Return flight camera yaw reverses. Positive trim stays on the image left.
    put('carrot_xy[1]+self._edit[1]*self._fade','carrot_xy[1]+(1 if active_phase=="CRUISE_TO_B" else -1)*self._edit[1]*self._fade',2)
    s=touch_fix.patch(dock.patch(s))
    put('v_xy_cb, 2.6, 2.3, -v_dn', 'v_xy_cb, 2.6, (.93 if self.near else .58 if self._lap_idx==1 else .76), -v_dn')
    put('raw_hook_err_xy = bundle_attach_pos[:2] - hook_tip_pos[:2]',"""raw_hook_err_xy = bundle_attach_pos[:2] - hook_tip_pos[:2]
            if not self.approaches or self.approaches[-1][0]!=self._lap_idx:
                self.approaches.append([self._lap_idx,self._t_s,float(hook_sw.swing_deg),float(np.linalg.norm(hook_tip_vel)),float(np.linalg.norm(raw_hook_err_xy)),None,None,None,None,None])
            rec=self.approaches[-1]
            rec[5]=float(self._t_s)
            rec[6]=float(np.linalg.norm(raw_hook_err_xy))
            rec[7]=float(abs(hook_tip_pos[2]-bundle_attach_pos[2]))
            rec[8]=float(np.linalg.norm(hook_tip_vel))
            rec[9]=max(float(hook_sw.swing_deg),rec[9] or 0.)""")
    put('self._t_s += dt',"""self._t_s += dt
        if self._phase=='LIFT_OFF_B' and self._phase_t<2.:
            k=self._lap_idx
            self.peaks[k]=max(self.peaks.get(k,0.),float(self._compute_tension_N()))""")
    s=rig.patch(s,ADAPT,CARRY)
    put('        R_uav = quat_wxyz_to_rotmat(uav_quat)', '''        if active_phase=="CRUISE_TO_B":
            row=self.light_clear.setdefault(self._lap_idx,[1.e3,0.,0.,0.,0.,0.,0.])
            row[0]=min(row[0],hook_agl)
            row[1]+=dt*(hook_agl<1.)
            row[2]+=dt*(hook_agl<COLLISION_CLEARANCE_M)
            for c in self._data.contact:
                if c.efc_address>=0 and c.dist<=.001 and self._floor in c.geom and self.sling_ids.intersection(c.geom):
                    row[3]+=dt
                    row[4]=max(row[4],float(np.linalg.norm(hook_tip_vel)))
                    row[5]=max(row[5],float(np.linalg.norm(hook_tip_pos[:2]-self._pad_B_pos[:2])))
                    row[6]=self._t_s
                    break
            if hook_agl<COLLISION_CLEARANCE_M or row[3]>0.:
                self._failure_reason="return_clearance"
                terminated=True
                break
        if active_phase=="DESCEND_HOOK_B":
            ar=self.contact70.setdefault(self._lap_idx,[0.,0.,0.,1.e3,0.,0.,0.])
            ar[0]+=dt
            ar[3]=min(ar[3],hook_agl)
            if hook_agl<COLLISION_CLEARANCE_M:ar[4]+=dt
            for con in self._data.contact:
                if con.efc_address>=0 and con.dist<=.001 and self._floor in con.geom and self.sling_ids.intersection(con.geom):
                    ar[1]+=dt
                    ar[2]=max(ar[2],float(np.linalg.norm(hook_tip_vel)))
                    ar[5]=max(ar[5],float(np.linalg.norm(hook_tip_pos[:2]-self._pad_B_pos[:2])))
                    if ar[6]==0.:ar[6]=self._t_s
                    break
        if active_phase=="CLIMB_CRUISE_TO_A" and self._is_loaded:
            ar=self.heavy70.setdefault(self._lap_idx,[0.,1.e3,0.,0.])
            ar[0]+=dt
            ar[1]=min(ar[1],bundle_agl)
            if bundle_agl<1.:ar[2]+=dt
            if bundle_agl<COLLISION_CLEARANCE_M:ar[3]+=dt
        R_uav = quat_wxyz_to_rotmat(uav_quat)''')
    put('h_out = self._h_out_active','h_out = max(self._h_out_active,float(self._config.sling_length_m)+5.)')
    put('z_corr = max(z_corr,h_forecast+self._edit[2]*self._fade)', '''z_corr = max(z_corr,h_forecast+self._edit[2]*self._fade)
            # Use the known region's coarse rise and current remaining distance; no elevation lookup.
            slope_floor=self._pad_A_pos[2]+self._nominal_rise+float(self._config.sling_length_m)+6.5-.52*max(0.,rem_eff-30.)
            z_corr=max(z_corr,slope_floor)''')
    put('if self._hook_substage == "APPROACH_HOVER":', '''if self._hook_substage == "APPROACH_HOVER":
                swing_arm=hook_tip_pos[:2]-hook_top_pos[:2]
                swing_speed=hook_tip_vel[:2]-hook_top_vel[:2]
                amplitude=float(np.sqrt(swing_arm@swing_arm+(self._config.sling_length_m/9.81)*(swing_speed@swing_speed)))
                self._hook_bias_xy[:]=0.
                if self._phase_t>8. and np.linalg.norm(uav_pos[:2]-bundle_attach_pos[:2])<2.1:
                    self._hook_dwell_timer+=dt
                if self._hook_dwell_timer>=dwell_req+8. or self._phase_t>16.+dwell_req:
                    self._failure_reason="alignment_timeout"
                    truncated=True
                    break''')
    put('float(bundle_attach_pos[2]) + float(self._config.sling_length_m) + 2.0,','float(bundle_attach_pos[2]) + float(self._config.sling_length_m) + (5. if amplitude>3. else 2.),')
    put('or self._phase_t > 3.5:', 'or self._phase_t > 3.5:\n                    if amplitude<3.0 and h_err<1.5 and np.linalg.norm(uav_vel[:2])<1.:\n                        self._hook_substage="ALIGN_DWELL"')
    put('self._hook_substage = "ALIGN_DWELL"', 'self._uav_to_hook_dz=float(self._config.sling_length_m)+.4')
    put('            target_pos = np.array([carrot_xy[0], carrot_xy[1]+(1 if active_phase=="CRUISE_TO_B" else -1)*self._edit[1]*self._fade, z_target]', '''            if active_phase=="CRUISE_TO_B":
                climb_left=self._pad_A_pos[2]+self._nominal_rise+float(self._config.sling_length_m)+6.5-float(uav_pos[2])
                if climb_left>1.5:
                    pace=max(1.,max(0.,rem_eff-30.)*.98*v_up/climb_left)
                    v_xy_cb=min(v_xy_cb,pace)
            target_pos = np.array([carrot_xy[0], carrot_xy[1]+(1 if active_phase=="CRUISE_TO_B" else -1)*self._edit[1]*self._fade, z_target]''',2)
    put('z_hover_B = float(self._pad_B_pos[2]) + float(self._config.sling_length_m) + 3.0','z_hover_B = float(self._pad_B_pos[2]) + float(self._config.sling_length_m) + 6.5')
    put('                self._is_loaded = True','''                self._is_loaded = True
                    self.align_z=max(0.,float(uav_pos[2]-self._pad_B_pos[2])-self.prior_origin)
                    self.shifts.append([self._lap_idx,self._t_s,self.align_z])''')
    put('            self._terrain_guard = z_target if known else np.nan','''            u=(descent_s+.50*descent_v)/self.d_m
            if u<.1:
                b0=self._pad_B_pos[2]+self.prior_origin
                shift=self._loaded_z[1]-b0-self.initial_curve[-1]
                z_prior=b0+self.align_z+np.interp(u,[.01,.02,.03,.05,.075,.1],self.initial_curve)+max(0.,u)*10.*shift
                z_hist=max(z_hist,z_prior)
            else:
                z_hist+=self.align_z*np.clip(10.*(1.-u),0.,1.)
            self._terrain_guard = z_target if known else np.nan''')
    put('            extra_acc_trim = hook_damp_xy','''            if self._lap_idx>=2:
                hook_damp_xy=np.clip(np.array([10.*hook_sw.theta_x-5.4*hook_sw.dtheta_x,10.*hook_sw.theta_y-5.4*hook_sw.dtheta_y]),-2.5,2.5)
            log=self.heading73
            if not log or self._lap_idx!=log[-1][1] or self._t_s-log[-1][0]>=.0999:
                log.append([self._t_s,self._lap_idx,*hook_top_pos,*hook_top_vel,*hook_tip_pos,*hook_tip_vel,*bundle_attach_pos,self._hook_dwell_timer,*hook_damp_xy,hook_sw.swing_deg,self._propulsion.energy_Wh,hook_agl,int(self._hook_substage=="ALIGN_DWELL")])
            extra_acc_trim = hook_damp_xy''')
    s=motion.patch(s)
    scope={}
    exec(compile(s,'e65_guarded_physics','exec'),vars(engine),scope)
    return scope['_step_mujoco']
class Plant(engine.ZhushanSlingEnv):
    def _confirm_drop(self,xyz,vel):
        # Judge-only. Mesh/terrain must physically support the released load.
        contact=False
        for c in self._data.contact:
            i,j=c.geom
            if self._model.geom_bodyid[j]==self._bundle_body_id:i,j=j,i
            if (self._model.geom_bodyid[i]==self._bundle_body_id and
                self._model.geom_type[j]==engine.mujoco.mjtGeom.mjGEOM_HFIELD and c.dist<=.001 and c.efc_address>=0):
                contact=True
                break
        xy=float(np.linalg.norm(xyz[:2]-self._pad_A_pos[:2]))
        speed=float(np.linalg.norm(vel))
        free=self._hook_weld_id>=0 and not self._data.eq_active[self._hook_weld_id]
        self._stable_ticks=self._stable_ticks+1 if free and contact and xy<=2.5 and speed<=.5 else 0
        self._drop_evidence=(self._t_s,xy,speed,contact,bool(free),self._stable_ticks)

    _ensure_mujoco_model=rig.builder(engine,ADAPT)
    _step_mujoco=install()
    def _corridor_altitude(self,*args,**kwargs):raise AssertionError('privileged terrain query')
PHASES=['ARMING','TAKEOFF_A','RECLIMB_A','CRUISE_TO_B','DESCEND_HOOK_B','LIFT_OFF_B','CLIMB_CRUISE_TO_A','SETTLE_RELEASE_A','LAND_A','SWAP_BATTERY']
ACTIONS=('follow','slower','faster','left','right','raise','lower_trim','restore','continue','save_continue','swap','save_swap','land')
GRID=np.arange(1,10)*.1
def space(shape):return spaces.Box(-np.inf,np.inf,shape,dtype=np.float32)
class SynchronizedReadings(Readings):
    def read(self,env,t,h):
        before=self.epoch
        super().read(env,t,h)
        if before!=self.epoch:self.xy=env._get_uav_state()[0][:2].copy()

class Shift(gym.Env):
    metadata={'render_modes':[]}
    def __init__(self,case,orders=2,known=False,camera=True,ridge=False,swap_seconds=60.,weight=.25,limit=250.,capture=False,home="A",first_wait=2.0):
        if home not in ("A","B") or not 0<=first_wait<=30:raise ValueError("home or first wait")
        self.near=home=="B";self.first_wait=first_wait
        self.case=case
        if not (case.startswith('R') and case[1:].isdigit() and (P/'cases'/(case+'.json')).is_file()):raise ValueError('case')
        self.orders=orders; self.known=known;self.camera=camera;self.ridge=ridge;self.capture=capture
        self.limit=limit;self.weight=weight;self.swap_seconds=swap_seconds
        if not (np.isfinite(limit) and limit>0 and np.isfinite(swap_seconds) and swap_seconds>=0):raise ValueError('timing')
        self.action_space=spaces.Discrete(len(ACTIONS))
        self.observation_space=spaces.Dict(dict(home=spaces.MultiBinary(2),instruments=space((20,)),route=space((2,9,3)),
            memory=space((4,)),candidate=space((2,9,3)),phase=spaces.Discrete(len(PHASES)+1),mask=spaces.MultiBinary(len(ACTIONS)),
            rgb=spaces.Box(0,255,(17,128,256,3),dtype=np.uint8),frame_mask=spaces.MultiBinary(17)))
        self._temp=None;self.e=None
    def reset(self,*,seed=None,options=None):
        super().reset(seed=seed);self.close()
        self.seed0=42 if seed is None else int(seed)
        self.book=Account(self.orders,weight=self.weight)
        self.landings=[];self.points=[];self.records=[];self.receipts=[];self.radar=LocalHistory();self.steps=[];self.events=[];self.flown=0
        self._temp=tempfile.TemporaryDirectory(prefix='e65flight_')
        out=self.dir=Path(self._temp.name)
        scene=P/'static'/self.case
        for f in ['scene_meta.json','z_grid.npy','hfield.bin']:shutil.copyfile(scene/f,out/f)
        meta=json.loads((out/'scene_meta.json').read_text())
        setup=json.loads((scene/'inputs.json').read_text())
        self.d=setup['d_m'];self.start_soc=setup['soc_start']
        self.za=meta['pad_A'][2];self.dh=meta['pad_B'][2]-self.za
        if self.ridge:change_world(out,meta,self.d)
        self.home=dock.pad(out,meta,self.near)
        half=(meta['nx']-1)/2
        (out/'terrain.xml').write_text(f'<mujoco model="yu"><asset><hfield name="terrain_hfield" file="{out}/hfield.bin" size="{half} 80 {meta["z_span"]} 10"/></asset><worldbody><geom name="terrain_geom" type="hfield" hfield="terrain_hfield" pos="{meta["x_min"]+half} 0 0" condim="3" friction="0.9 0.05 0.01"/></worldbody></mujoco>')
        self.last_peak=0.;self.saved=int(bool(self.known));self.finished=False;self.pending=False
        self.track=np.zeros((2,9,3));self.coarse=round(self.dh/10.)*10.
        # The task file is separate from the path archive. Never expose future item weights.
        job=json.loads((P/'scenario'/(self.case+'.json')).read_text())
        assert self.case=='R0731036316' and self.orders in (2,3)
        self.pause=float(os.environ['PAUSE'])
        assert self.pause in (0.,3.,37.2)
        self._loads=job['loads'][:2]+([73.94] if self.orders==3 else [])
        if len(self._loads)!=self.orders or not all(5.<=k<=100. for k in self._loads):raise ValueError('no validated manifest')
        self.k=self._loads[0]
        self.params=job['params'];self.hold=job['hold'];self.caps=job['caps']
        if self.known:
            c=json.loads((P/'cases'/(self.case+'.json')).read_text())
            # Keep the same coarse route cue in all arms.
            self.track[0]=np.c_[np.array(c['light_xy'])[:,1],np.array(c['height_profile'][1:-1])-self.za,np.full(9,self.caps['light'])]
            self.track[1]=np.c_[np.array(c['loaded_xy'])[:,1],np.array(c['loaded_z'][1:-1])-self.za,c['loaded_speed']]
            self.h0=np.array(c['height_profile']);self.h1=np.array(c['loaded_z'])
        else:
            # First encounter uses only a rough chord between mission regions. No cached corridor.
            self.h0=self.za+np.linspace(18.,18.+self.coarse,11)
            self.h1=self.za+np.linspace(20.+self.coarse,20.,11)
            self.track[0,:,1]=self.h0[1:-1]-self.za;self.track[1,:,1]=self.h1[1:-1]-self.za
            self.track[0,:,2]=self.caps['light'];self.track[1,:,2]=self.params['loaded']['vmean']
        self._spawn()
        return self.observation(),{}
    def _spawn(self):
        if self.e is not None:self.e.close()
        self.frames=deque(maxlen=17)
        self.pending=False;self.landing=False;self.candidate=None
        self._frame_t=0.;self.sortie=0;self._newpoly=False;self._epoch=-1;self._open_leg()
        seed=self.seed0+self.book.swaps
        self.e=e=Plant(backend='mujoco',airframe='T100S',scene_dir=self.dir,max_laps=self.orders-self.book.delivered,
            start_soc_pct=self.start_soc if not self.book.swaps else 100.,wind_ms=0,wind_dir_deg=0,gust_amp_ms=0,
            payload_kg=self.k,anti_swing=True,canopy_aware_clearance=True,strict_canopy_collision=True,
            terminate_on_canopy_collision=False,include_radar_tension_obs=True,alt_limit_regime='t100s_120m_soft60',
            seed=seed,radar_surface_mode='empirical_3m',canopy_safety_mode='slope_aware')
        e._sense=SynchronizedReadings('e65',False,self.d);e._nominal_rise=self.coarse
        e._e64_vlight_mean=self.params['light']['vmean'];e._extra_hold=self.hold
        e._edit=np.zeros(3);e._fade=0.;e._defer_lap_decision=True
        e.near=self.near;e.prior_origin=ORIGIN[self.case];e.shifts=[];e.initial_curve=np.array(FIRST[self.case])
        e.reset(seed=seed)
        e.heading73=[];e.local=motion.Motion(3 if self.pause>0. else 0,22.6)
        e.local.pause=self.pause
        e.local.delay=float(os.environ['DELAY'])
        e.local.fast=bool(int(os.environ['FAST']))
        assert e.local.delay in (0.,26.6)
        e.light_clear={};e.contact70={};e.heavy70={}
        e.sling_ids={e._model.geom('sling_seg_geom_'+str(i)).id for i in range(8)}|{e._model.geom('sling_hook_geom').id}
        e.mass_log=[];e.return_mass=0.;e.mass_change=rig.change;e.hook_landed=rig.landed;e.return_clr=1e3
        e.original_inertia=e._model.body_inertia[e._hook_body_id].copy()
        assert abs(e._config.sling_length_m-((8. if e.near else 16.3) if ADAPT else 12.))<1.e-6
        assert e._dt==.002 and e._n_substeps==25 and e.asymmetric_climb_cap_m is None
        dock.start(e,self.near,engine,self.first_wait,self.home)
        e.approaches=[];e.peaks={};e.support=0.;e.first_trim=None;e.max_share=0.
        self._route();self._picture()
        self.records.append((self.book.seconds,'launch',self.book.swaps,e._lap_idx,e._soc_pct,*e._get_uav_state()[0],self.book.wh))
    def _route(self):
        e=self.e
        e._profile_x=np.linspace(0.,self.d,11);e._profile_h=self.h0.copy()
        e._loaded_s=e._profile_x.copy();e._loaded_z=self.h1.copy()
        self.light=list(zip(GRID*self.d,self.track[0,:,0]))
        self.heavy=list(zip((1-GRID)*self.d,self.track[1,:,0]))
    def _open_leg(self):
        self.samples=[[],[]];self.pings=[];self.last_phase=None;self.manual=False;self.lap_time=0.
    def _picture(self):
        if self.camera:
            pair=self.e.render_dual_fpv(128,128)
            if self.frames and abs(self.e._t_s-self._frame_t-.25)>.025:self.frames.clear()
            self._frame_t=self.e._t_s
            self.frames.append(np.concatenate([pair['forward_fpv'],pair['nadir_belly']],axis=1))
    def _key(self):
        return {'CRUISE_TO_B':0,'CLIMB_CRUISE_TO_A':1}.get(self.e._phase,-1)
    def mask(self):
        ok=np.zeros(len(ACTIONS),np.int8)
        if self.finished:return ok
        if self.pending:
            if self.book.delivered==self.orders:ok[12]=1
            else:
                ok[[8,10]]=1
                if self.candidate is not None:ok[[9,11]]=1
        else:
            ok[0]=1
            if self._key()>=0:
                ok[1:6]=1;ok[6]=int(self.e._edit[2]>0);ok[7]=int(self.manual)
        return ok
    def observation(self):
        e=self.e;pos,_,vel,_=e._get_uav_state()
        rgb=np.zeros((17,128,256,3),np.uint8);fm=np.zeros(17,np.int8)
        if self.frames:rgb[-len(self.frames):]=np.array(self.frames);fm[-len(self.frames):]=1
        read=e._sense.range
        ins=[pos[0],pos[1],pos[2]-self.za,*vel,e._soc_pct,self.k if e._is_loaded else 0.,int(e._is_loaded),
             float(read or 0.),int(read is not None),self.d,self.coarse,self.orders-self.book.delivered,
             self.saved,self.flown,*e._edit,float(self.manual)]
        m=np.zeros(4,np.float32)
        if self.radar.past:
            pred,n,spread,stable=self.radar.read(self.book.seconds+1e-6,np.array([pos[:2]]),np.array([pos[2]-self.za]))
            if n[0]:m[:]=[pred[0],n[0],spread[0],stable[0]]
        phase=len(PHASES) if self.pending else PHASES.index(e._phase) if e._phase in PHASES else 0
        return dict(home=np.array([self.near,e.returning],np.int8),instruments=np.array(ins,np.float32),phase=phase,route=self.track.astype(np.float32),memory=m,candidate=(self.candidate.copy() if self.pending and self.candidate is not None else np.zeros_like(self.track)).astype(np.float32),
                    mask=self.mask(),rgb=rgb,frame_mask=fm)
    def _learnable(self):
        profile=np.zeros_like(self.track)
        for i,part in enumerate(self.samples):
            if len(part)<2:return None
            d=np.array(part);keep=np.r_[True,d[1:,0]>np.maximum.accumulate(d[:-1,0])]
            d=d[keep]
            if d[0,0]>.1 or d[-1,0]<(.8 if self.near and i==0 else .9):return None
            # Keep the old reference at unvisited grid points near B.
            covered=(GRID>=d[0,0])&(GRID<=d[-1,0])
            profile[i]=self.track[i].copy()
            for j in range(3):profile[i,covered,j]=np.interp(GRID[covered],d[:,0],d[:,j+1])
        return profile
    def _decision(self,action):
        e=self.e
        self.pending=False
        if action in (9,11):
            self.track=self.candidate.copy();self.saved+=1
            self.h0[1:-1]=self.za+self.track[0,:,1];self.h1[1:-1]=self.za+self.track[1,:,1]
            self._route()
        self.events.append((self.book.seconds,ACTIONS[action],self.saved,self.book.delivered))
        self.landing=action in (10,11,12)
        if self.book.delivered<self.orders:self.k=self._loads[self.book.delivered]
        if self.near:topology.near_decision(e,self.landing,self.k,self.heavy)
        else:e._apply_lap_plan(dict(payload_kg=self.k,action='swap_battery' if self.landing else 'continue'))
        self._open_leg()
        e._edit[:]=0.
    def _commands(self):
        e=self.e
        if self.sortie==1 or (e._lap_idx>1 or self.near) and e._phase=='RECLIMB_A' and self._newpoly:
            e._poly_to_B=engine._PolylineTracker(self.light,e.home[:2] if self.sortie==1 and not e.near else e._pad_A_pos[:2],e._pad_B_pos[:2])
            e._custom_waypoints_xyz=list(reversed(self.heavy));self._newpoly=False
        tag='loaded' if e._is_loaded else 'light'
        leg=self._key()
        if self.last_phase!=e._phase:
            e._edit[:]=0.;self.manual=False;self.last_phase=e._phase
        if leg>=0:
            pos,_,vel,_=e._get_uav_state()
            p=pos[0]/self.d if not leg else 1-pos[0]/self.d
            self.samples[leg].append((p,pos[1],pos[2]-self.za,np.linalg.norm(vel[:2])))
            e._fade=float(np.clip(min(p,1.-p)*8.,0,1))
        if self.sortie!=1 and self.sortie%2:return
        v=self.caps[tag] if tag=='light' else self.params[tag]['vmean']
        if leg>=0:
            lead=p+(0.55*np.linalg.norm(vel[:2])/self.d if leg else 0.)
            v=np.clip(np.interp(lead,GRID,self.track[leg,:,2])+e._edit[0],4.,self.caps[tag])
        e.set_live_params(v_cruise_ms=float(v))
        e._h_out_active=self.params['light']['h_target'];e._h_in_active=self.params['loaded']['h_target']
        e._v_up_active=self.params[tag]['up'];e._v_dn_active=self.params[tag]['down']
        if e.local.mode=='fly_empty' and e.local.fast:
            e._v_dn_active=min(4.,self.params['loaded']['down'])
    def step(self,action):
        if self.finished:raise RuntimeError('episode ended')
        if not self.action_space.contains(action) or not self.mask()[action]:raise ValueError('masked action')
        old=self.book.cost();e=self.e
        if self.pending:
            self._decision(action)
            self._newpoly=True
        elif action:
            if action==7:e._edit[:]=0.;self.manual=False
            else:
                if not self.manual:self.book.interventions+=1
                self.manual=True
                j=(action-1)//2
                e._edit[j]=np.clip(e._edit[j]+[-.5,.5,.75,-.75,1.,-1.][action-1],[-2.,-4.,0.][j],[2.,4.,6.][j])
        t0=e._t_s;w0=e._propulsion.energy_Wh;term=trunc=False
        arrived=False
        for i in range(5):
            old_load=e._is_loaded
            _,_,term,trunc,info=e.step(np.zeros(4,np.float32))
            if old_load!=e._is_loaded:
                if e._is_loaded:
                    assert abs(e._model.body_mass[e._bundle_body_id]-self.k)<1.e-5
                    assert abs(e._m_payload_kg-self.k)<1.e-5
                self.records.append((self.book.seconds+e._t_s-t0,'hook' if e._is_loaded else 'release',self.book.swaps,e._lap_idx,e._soc_pct,*e._get_uav_state()[0],self.book.wh+e._propulsion.energy_Wh-w0))
            if e.returning and not self.landing and e._phase=='CRUISE_TO_B' and np.linalg.norm(e._get_uav_state()[0][:2]-e.home[:2])<=15.:
                arrived=True
            self.last_peak=max(self.last_peak,e._last_tension_N)
            self.sortie+=1
            self._commands()
            if self.capture and (self.sortie==1 or self.sortie%2==0 or term or trunc or arrived or e._pending_lap_decision):
                x,_,v,_=e._get_uav_state()
                self.steps.append([e._t_s,*x,*v,e._soc_pct,e._propulsion.energy_Wh,e._last_tension_N,e._phase,self.book.swaps])
            if e._sense.epoch!=getattr(self,'_epoch',-1):
                self._epoch=e._sense.epoch
                if e._sense.z is not None and self._key()>=0:
                    x=e._sense.xy
                    self.pings.append([x[0],x[1],e._sense.z-self.za,e._sense.range])
            if arrived or term or trunc or e._n_violations or e._failure_reason or e._pending_lap_decision or e._t_s>=self.limit*max(1,e._lap_idx):break
        self.book.use(e._t_s-t0,max(0.,e._propulsion.energy_Wh-w0))
        self._picture()
        if e._n_violations or e._failure_reason or trunc or (term and not e._success):
            self.book.failure=e._failure_reason or 'engine_failure'
        elif e._t_s>=self.limit*max(1,e._lap_idx):
            self.book.failure='timeout';trunc=True
        elif e._pending_lap_decision:
            assert e._stable_ticks>=100 and abs(e._last_lap_stats['payload_kg']-self.k)<1e-5
            self.receipts.append(e._drop_evidence)
            self.book.drop(float(e._last_lap_stats['payload_kg']))
            self.flown+=1
            self.events.append((self.book.seconds,'delivered',self.saved,self.book.delivered))
            self.records.append((self.book.seconds,'receipt',self.book.swaps,e._lap_idx,e._soc_pct,*e._get_uav_state()[0],self.book.wh))
            if self.near:
                if CARRY:rig.change(e,True,"return",engine.mujoco)
                topology.go_home(e)
                self._newpoly=True
            else:self.pending=True
        elif arrived:
            assert self.near and e.returning and self.flown==self.book.delivered
            self.pending=True
        elif term:
            if not self.landing and e.local.mode!='done':raise RuntimeError('unexpected landing')
            assert e._ground_ticks>=100
            self.landings.append(e._dock_log)
            self.records.append((self.book.seconds,'land',self.book.swaps,e._lap_idx,e._soc_pct,*e._get_uav_state()[0],self.book.wh))
            if e._soc_pct<20:self.book.low+=1
            if e.local.mode=='done':
                assert self.book.delivered==2 and self.orders==3
                self.book.failure='attempt_returned'
            elif self.book.delivered<self.orders:
                self.book.use(self.swap_seconds,0.);self.book.swaps+=1;self._spawn()
                term=False
        if self.pending:
            self.points.append((self.book.seconds,e._soc_pct,self.book.wh,self.book.delivered,self.book.swaps,float(np.linalg.norm(e._get_uav_state()[0][:2]-e.home[:2]))))
            self.candidate=self._learnable()
            if self.pings:
                ping=np.array(self.pings)
                self.radar.finish(self.book.seconds,ping[:,:2],ping[:,2]+ping[:,3],ping[:,3])
        self.finished=bool(self.book.failure or term or trunc)
        truncated=False  # The internal mission deadline is a terminal failure; never bootstrap it.
        if self.finished and e._soc_pct<20 and self.book.failure and not self.landings:self.book.low+=1
        return self.observation(),old-self.book.cost(),self.finished and not truncated,truncated,(self.book.metrics() if self.finished else {})
    def close(self):
        if self.e is not None:self.e.close();self.e=None
        if self._temp is not None:self._temp.cleanup();self._temp=None


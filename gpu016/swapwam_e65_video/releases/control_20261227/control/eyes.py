"""Counterfactual camera-only test at common poses. No graphics hardware."""
from pathlib import Path
import os,sys,json,hashlib
assert os.environ['MUJOCO_GL']=='osmesa'
from types import SimpleNamespace
import numpy as np,pandas as pd,mujoco
from zhushan_env.env_gym import ZhushanSlingEnv as Sim
from hidden import test
root=Path(__file__).resolve().parent
def clip(p,positions,wall):
    geo=json.loads((p/'scene_meta.json').read_text())
    center=(geo['x_min']+geo['x_max'])/2.
    # World-only test. Opaque baffle is independent of map version; no shadows.
    block='' if wall is None else f'<geom type="box" pos="{wall} 0 0" size="1 150 400" rgba=".45 .45 .45 1"/>'
    xml=f"""<mujoco><statistic center="{center} 0 0" extent="500"/>
    <visual><map znear="0.0001" zfar="2"/><quality offsamples="1"/></visual>
    <asset><hfield name="land" file="{p}/hfield.bin" size="{(geo['nx']-1)/2} 80 {geo['z_span']} 10"/></asset>
    <worldbody><geom type="hfield" hfield="land" pos="{center} 0 0" rgba=".41 .57 .27 1"/>{block}
    <body name="eye" mocap="true" pos="0 0 0"/></worldbody></mujoco>"""
    m=mujoco.MjModel.from_xml_string(xml)
    d=mujoco.MjData(m)
    e=SimpleNamespace(backend='mujoco',_ensure_mujoco_model=lambda:None,_model=m,_data=d,_uav_body_id=m.body('eye').id,scene_meta=geo,_phase='CRUISE_TO_B')
    pixels=[]
    try:
        for xyz in positions:
            d.mocap_pos[0]=xyz
            mujoco.mj_forward(m,d)
            v=Sim.render_dual_fpv(e,128,128)
            pixels.append(np.concatenate([v['forward_fpv'],v['nadir_belly']],axis=1))
    finally:
        if getattr(e,'_dual_renderer',None) is not None:e._dual_renderer.close()
    return np.stack(pixels)
def main():
    stats=[]
    for rid in ['R7875193180','R2196200444']:
        p=root/'full'/rid
        q=root/'full_ridge'/rid
        a=np.load(p/'control.npz')['x']
        b=np.load(q/'control.npz')['x']
        row=test('full',rid)
        i=np.argmin(abs(a[:,0]-row['target_first']))
        ticks=np.arange(i-2000,i+1,125)
        assert ticks[0]>=0 and np.array_equal(a[:i+1,:8],b[:i+1,:8])
        for shield in [True,False]:
            wall=row['edge']-8 if shield else None
            left=clip(p,a[ticks,1:4],wall)
            right=clip(q,b[ticks,1:4],wall)
            assert left.shape==(17,128,256,3) and left.std()>1
            np.savez_compressed(root/('clip_'+rid+'_'+str(int(shield))+'.npz'),left=left,right=right,t=a[ticks,0])
            pix=np.any(left!=right,axis=3)
            for view,v in [('forward',pix[:,:,:128]),('down',pix[:,:,128:])]:
                diff=v.sum((1,2))
                stats.append(dict(rid=rid,shield=shield,view=view,changed_frames=(diff>0).sum(),changed_last=int(diff[-1]),changed_total=int(diff.sum()),pixels=v.size,variance=float(left.std())))
                print(stats[-1],flush=True)
    pd.DataFrame(stats).to_csv(root/'camera.csv',index=False)
if __name__=='__main__':main()

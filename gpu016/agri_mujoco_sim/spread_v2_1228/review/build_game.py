from example import *
from spatial import openmaps,sample
import spatial
def build():
    g=flight('8689f6ed145a444a')
    assert np.allclose(np.diff(g.t_s),.1,atol=.0001)
    cols=['t_s','local_x_m','local_y_m','vxy','spread_on','spread_valve','spread_rate','radar_alt_m','hopper_g','swath_m']
    frame=g[cols].astype(float).copy()
    frame['hopper_g']/=1000;frame['spread_on']=frame.spread_on.astype(int)
    openmaps()
    x,y=np.meshgrid(np.arange(80)-9.5,75.5-np.arange(86))
    la=np.deg2rad(g.lat.to_numpy(float));lo=g.lon.to_numpy(float)
    # Anchor to median origin, using 10 Hz local XY to remove float32 GPS steps.
    u=(lo/360+.5)*WIDTH
    v=(.5-np.arcsinh(np.tan(la))/(2*np.pi))*WIDTH
    scale=pix*np.cos(np.nanmedian(la))
    x0=np.nanmedian(u-g.local_x_m.to_numpy(float)/scale)
    y0=np.nanmedian(v+g.local_y_m.to_numpy(float)/scale)
    land=sample(x0+x/scale,y0-y/scale)&3
    print('labels',np.unique(land,return_counts=True),flush=True)
    duel={'rows':json.loads(frame.to_json(orient='values',double_precision=3)),'mask':[''.join(map(str,row)) for row in land]}
    trace=pd.read_csv('out/trace_0e596262e83afec3.csv.gz')
    trial={'title':'T100S · 跟踪样例 01 · 10 Hz 遥测与 500 Hz 动力学','rows':json.loads(trace[['t_s','actual_speed','sim_speed','q_proxy','scale_kg','oof_kg']].to_json(orient='values',double_precision=4))}
    html=Path('田埂飞手.html').read_text()
    html=html.replace('window.FIELD_TRIAL=null','window.FIELD_TRIAL='+json.dumps(trial,separators=(',',':')))
    a=html.index(' if(m>0){',html.index('function step()'))
    b=html.index(" if(mode==='settle'&&!particles",a)
    html=html[:a]+' localBallistics(m);\n'+html[b:]
    html=html.replace('reset();let last=',Path('dynamics.js').read_text()+'\nreset();let last=').replace('step();acc-=.1','if(liveMode)liveStep();else step();acc-=.1')
    html=html.replace('轻量离线模拟 ·',"""'+(liveMode?'MuJoCo 500 Hz · 10 Hz 操作 · 100 Hz 颗粒弹道':'离线简化飞行 · 100 Hz 颗粒弹道')+' ·""").replace('轻量飞行、风场和抛撒采用简化假设','机身运动和落点会随所选引擎改变').replace('以上为轻量模拟。','流量与绞龙转速的换算为经验近似。')
    html=html.replace("modal('练习结算',","if(liveMode)rows.push(['模型耗电',p.energy.toFixed(1)+' Wh']);modal('练习结算',")
    html=html.replace("put('state',ready?", "put('state',mode==='done'?'已结算':ready?")
    html=html.replace('</body>', '<script>window.DUEL_DATA='+json.dumps(duel,separators=(',',':'))+';\n'+Path('duel.js').read_text()+'</script></body>')
    Path('田埂飞手_实飞版.html').write_text(html)
if __name__=='__main__':build()

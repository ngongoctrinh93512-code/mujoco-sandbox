"""Rebuild mode-selectable replay. --sample requires Mac mirror and spatial cache."""
from pathlib import Path
import sys,json,os
r=Path(__file__).resolve().parent
os.chdir(r.parent)
sys.path.insert(0,str(r.parent))
def sample_tracks():
    from example import flight
    from spatial import WIDTH,pix,sample,openmaps
    import numpy as np,pandas as pd
    labels=pd.read_parquet(r/'tagged.parquet').set_index('fid')
    openmaps()
    episodes=[]
    for key,kind,wins in [('8689f6ed145a444a','手动',[(32,58),(90,134),(151,181)]),('00aceda93368e236','自动',[(6,26),(70,90),(124,158)])]:
        g=flight(key)
        assert labels.loc[key,'分组']==kind and labels.loc[key,'drone_type']=='T70P'
        la=np.deg2rad(g.lat.to_numpy(float));lo=g.lon.to_numpy(float)
        scale=pix*np.cos(np.nanmedian(la))
        x0=np.nanmedian((lo/360+.5)*WIDTH-g.local_x_m.to_numpy(float)/scale)
        y0=np.nanmedian((.5-np.arcsinh(np.tan(la))/(2*np.pi))*WIDTH+g.local_y_m.to_numpy(float)/scale)
        for start,end in wins:
            t=g[g.t_s.between(start,end)]
            assert len(t)==10*(end-start)+1 and np.allclose(np.diff(t.t_s),.1,atol=.0001)
            assert t.swath_m.dropna().eq(8).all()
            a=t['t_s local_x_m local_y_m vxy spread_on spread_valve spread_rate radar_alt_m hopper_g swath_m mode'.split()].astype(float).copy()
            a.hopper_g/=1000
            dx=(a.local_x_m.min()+a.local_x_m.max())/2-30
            dy=(a.local_y_m.min()+a.local_y_m.max())/2-33
            a.local_x_m-=dx;a.local_y_m-=dy
            assert a.local_x_m.between(-8,68).all() and a.local_y_m.between(-8,74).all()
            x,y=np.meshgrid(np.arange(80)-9.5+dx,75.5-np.arange(86)+dy)
            mask=sample(x0+x/scale,y0-y/scale)&3
            print(kind,start,end,'mask valid',np.mean(mask!=3),flush=True)
            episodes.append(dict(kind=kind,span=[start,end],rows=json.loads(a.to_json(orient='values',double_precision=3)),mask=[''.join(map(str,v)) for v in mask]))
    (r/'episodes.json').write_text(json.dumps(episodes,ensure_ascii=False,separators=(',',':')))
if '--sample' in sys.argv:sample_tracks()
html=Path('田埂飞手_实飞版.html').read_text()
start=html.index('window.DUEL_DATA=')
end=html.index('</script>',start)
js=(Path('duel.js') if Path('duel.js').exists() else Path('review/duel.js')).read_text()
def patch(old,new):
    global js
    assert js.count(old)==1,old
    js=js.replace(old,new)
patch('const data=window.DUEL_DATA, el=', 'const clips=window.DUEL_DATA;let data=clips[0],group=0; const el=')
patch('const windows=[[32,58],[90,134],[151,181]], lime=', 'let windows=clips.slice(0,3).map(c=>c.span); const lime=')
patch(' data.mask.forEach',' function paint(){data.mask.forEach')
patch(' }));\n function leave',' }));}\n function leave')
patch('rows=data.rows.filter','data=clips[3*group+idx];paint();rows=data.rows.filter')
patch("T70P　·　手动标记　·　","T70P　·　'+data.kind+'记录　·　8 m　·　")
patch("if(intro)html+='<div class=\"row\">'+windows", """if(intro)html+='<div class="row" style="margin:9px 0">'+['手动实飞','自动实飞'].map((n,k)=>'<button id="group'+k+'" aria-pressed="'+(k===group)+'" class="'+(k===group?'lime':'')+'">'+n+'</button>').join('')+'</div><div class="row">'+windows""")
patch('if(intro)windows.forEach((_,i)=>el(\'ds\'+i).onclick=()=>select(i));',"""if(intro){[0,1].forEach(k=>el('group'+k).onclick=()=>{group=k;windows=clips.slice(3*k,3*k+3).map(c=>c.span);select(0)});windows.forEach((_,i)=>el('ds'+i).onclick=()=>select(i))}""")
patch('平台标记为手动，可能有辅助，无摇杆信号。挑战对照记录，不代表最佳操作。',"""'+(group?'自动组对照系统闸态，不能归为飞手操作。':'手动组可能有辅助，无摇杆记录。')+'两组为不同机身，8 m 是记录幅宽。""")
patch("['绞龙代理 rpm','甩盘 rpm','雷达高 m','余料 kg','行距 m']","['绞龙代理 rpm','盘速代理 rpm','雷达高 m','余料 kg','记录幅宽 m']")
patch("el('dobs').textContent=record[4]==null?'缺测':record[4]?'开闸':'关闸';","el('dobs').textContent=(record[10]===1?'手动':record[10]===4?'自动':'模式缺测')+' · '+(record[4]==null?'缺测':record[4]?'开闸':'关闸');")
patch('微操挑战','跟飞挑战')
html=html[:start]+'window.DUEL_DATA='+(r/'episodes.json').read_text()+';\n'+js+html[end:]
html=html.replace("location.port==='8876'","location.port==='8896'").replace('>微操挑战<','>手动 / 自动跟飞<').replace('T100S · 跟踪样例 01','T100S · 自动记录 01')
(r/'田埂飞手_双模式.html').write_text(html)

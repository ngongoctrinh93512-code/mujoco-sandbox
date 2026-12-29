"""Compare camera controls step-for-step. Inspect the non-uniform transitions without using future observations."""
from pathlib import Path
import json,sys
root=Path(__file__).resolve().parent
def get(file):return json.loads((root/file).read_text())
def run():
    seq,latest,off,head=[get('views/'+k+'.json') for k in ('sequence','latest','off','no_render')]
    l=seq['rows'];loss=0;resets=[];distinct=0
    for branch in [latest,off,head]:
        assert len(branch['rows'])==len(l)
        assert branch['metrics']==seq['metrics'] and branch['records']==seq['records']
    for i,(x,y,z,w) in enumerate(zip(l,latest['rows'],off['rows'],head['rows'])):
        assert x[:2]==y[:2]==z[:2]==w[:2] and x[5:]==y[5:]==z[5:]==w[5:]
        assert x[2]==y[2]==min(i+1,17) and z[2]==w[2]==0 and x[3]==y[3]
        assert z[4]==w[4] and z[4]!=x[4]
        old=1 if i==0 or abs(x[5]-l[i-1][5]-.25)>.025 else min(17,l[i-1][6]+1)
        assert x[6]==old
        if i and old==1:resets.append(dict(step=i,t=x[5],dt=x[5]-l[i-1][5],old=old,kept=x[2]))
        loss+=old<x[2]
        distinct+=x[4]!=y[4]
    assert len(l)==454 and loss==32 and len(resets)==2 and distinct>400
    return dict(steps=len(l),identical_nonvisual=True,matching_current_frames=True,different_stacks=distinct,old_shortened_steps=loss,short_steps=resets,seconds=seq['metrics']['seconds'],wh=seq['metrics']['wh'])
if __name__=='__main__':
    r=run();print(r)
    if '--write' in sys.argv:(root/'video.json').write_text(json.dumps(r,indent=2)+'\n')
    assert r==get('video.json')


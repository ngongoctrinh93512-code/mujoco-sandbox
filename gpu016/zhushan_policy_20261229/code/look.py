"""Internal video QC, rendered data only. 3 time points for every scene."""
from pathlib import Path
import numpy as np,subprocess as sp
import matplotlib.pyplot as plt
z=sorted(Path('render').glob('*/view.mp4'))
assert len(z)==20
for k in range(4):
    fig,axes=plt.subplots(5,3,figsize=(10,8.3))
    for i,p in enumerate(z[k*5:k*5+5]):
        raw=sp.check_output(['ffmpeg','-loglevel','error','-i',str(p),'-f','rawvideo','-pix_fmt','rgb24','-'])
        f=np.frombuffer(raw,dtype=np.uint8).reshape(17,160,320,3)
        for j,t in enumerate([0,8,16]):
            ax=axes[i,j]
            ax.imshow(f[t]);ax.set_xticks([]);ax.set_yticks([])
            if j==0:ax.set_ylabel(p.parent.name,fontsize=8)
            if i==0:ax.set_title(['−8 s','−4 s','Decision frame'][j])
    fig.tight_layout(pad=.4)
    fig.savefig(f'checks/render_{k}.jpg',dpi=94)
    plt.close(fig)

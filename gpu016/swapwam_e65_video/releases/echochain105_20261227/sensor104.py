"""Optional historical echo predictor. No task labels, pixel tags, future pad positions or outcomes."""
import numpy as np
from scipy.spatial import cKDTree
class Survey:
    def __init__(self,path):
        self.index={0:[],1:[]}
        with np.load(path,allow_pickle=False) as data:
            for k in data.files:
                assert k in {'s%d_%d'%(phase,i) for phase in [0,1] for i in range(5)}
                a=data[k]
                assert np.isfinite(a).all() and a.shape[1]==3
                self.index[int(k[1])].append((cKDTree(a[:,:2]),a[:,2]))
    def offset(self,xy,load):
        n=len(xy);values=[]
        for tree,v in self.index[int(load)]:
            d,j=tree.query(xy,distance_upper_bound=8.)
            ok=np.isfinite(d);z=np.full(n,np.nan);z[ok]=v[j[ok]]
            values.append(z)
        if not values:return np.zeros(n),np.zeros(n,int)
        a=np.stack(values)
        return np.ma.median(np.ma.masked_invalid(a),axis=0).filled(0.),np.sum(np.isfinite(a),axis=0)

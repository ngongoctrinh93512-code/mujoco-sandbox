"""Public observation encoding and age-limited visual cache lookup."""
import numpy as np, math
def ego14(row,phist):
    t,x,alt,soc,vz,vxy,rad,lock,dem,roll,pitch,sw,ten=row[:13]
    mass=phist['mass'];loaded=phist['loaded']
    return np.array([soc/100.,mass/100. if loaded else 0.,float(loaded),vz/10,vxy/15,np.clip(rad,0.,60.)/30,
        lock,np.clip(alt-dem,-10,120)/40.,math.degrees(roll)/30.,math.degrees(pitch)/30.,sw/25.,ten/1200.,
        np.clip(rad-phist['rad0'],-30,30)/30.,np.clip(phist['ten_std'],0,300)/150],np.float32)
def canonical(d,x,terrain,loaded,kg,h,v):
    # Public coarse ground only. Same normalization as canonical_io_v26 with a real empty-leg bit.
    z=np.asarray(terrain)
    fwd=np.arange(17)*.5*v
    f=np.clip(x+(-1 if loaded else 1)*fwd,0,d)
    a=np.zeros((16,7),np.float32)
    a[:,0]=kg/72 if loaded else 0.
    a[:,2]=v/12.
    a[:,3]=np.clip(np.diff(np.interp(f,z[:,0],z[:,1]))*2.,-8.,8.)/6.
    a[:,4]=h/30.;a[:,5]=float(loaded)
    a[:,6]=.5*np.clip(fwd[1:]/80.,-1.5,1.5)+.5*np.arange(1,17)/16.
    return a
def bin_for(positions,travelled):
    # No nearest-neighbor lookahead.
    return max(0,int(np.searchsorted(positions,max(0.,travelled),side='right')-1))


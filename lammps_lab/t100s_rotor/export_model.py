"""Optional source of the 37-part mesh. Export locally without re-running DEM."""
import json
import math
from .geometry import CFG as g, BASE
import trimesh as tm
import numpy as np
from math import sin,cos,pi


def main():
    # modelling coordinates mm, +Z up. Rotate for glTF (metres, +Y up).
    R=g['reference_radius_m']*1000
    H=R*g["height_R"]
    T=R*g['thickness_R']
    parts=[]
    scene=tm.Scene()
    def add(gr,name,obj,color,metal=.55,rough=.42):
        col=list(bytes.fromhex(color))+[255]
        parts.append([gr,name,int(color,16),metal,rough,np.round(obj.vertices,4).ravel().tolist(),obj.faces.ravel().tolist()])
        obj.visual=tm.visual.TextureVisuals(material=tm.visual.material.PBRMaterial(baseColorFactor=col,metallicFactor=metal,roughnessFactor=rough,doubleSided=True))
        tr=np.array([[.001,0,0,0],[0,0,.001,0],[0,-.001,0,0],[0,0,0,1]])
        scene.add_geometry(obj,geom_name=name,node_name=name,transform=tr)
    def cyl(r,h,z,x=0,y=0,n=96):
        return tm.creation.cylinder(radius=r,height=h,sections=n).apply_translation((x,y,z))
    def lathe(path):
        pts=np.asarray([*path,path[0]],float)
        return tm.creation.revolve(pts,sections=144)
    def bar(a,b,w,h,z):
        dx,dy=b[0]-a[0],b[1]-a[1]
        m=tm.creation.box([math.hypot(dx,dy),w,h])
        m.apply_transform(tm.transformations.rotation_matrix(math.atan2(dy,dx),[0,0,1]))
        return m.apply_translation([(a[0]+b[0])/2,(a[1]+b[1])/2,z])
    silver='96a9b1';graph='34414b';gold='d48532';blue='387d8d'
    add(0,'disc',lathe([(R*.075,-1.5),(R,-1.5),(R,0),(R*.075,0)]),silver)
    add(0,'boss',lathe([(7,-3),(R*g["hub_R"],-3),(R*g["hub_R"],H),(7,H)]),'798991')
    add(0,'collar',lathe([(6.3,H),(10,H),(10,H+8),(6.3,H+8)]),graph)
    for i,sign in enumerate([1,-1]):
        for j,line in enumerate(g['vane_lines_R']):
            xy=np.array(line)*R*sign
            for k,(a,b) in enumerate(zip(xy,xy[1:])):
                add(0,f'vane{i}_{j}_{k}',bar(a,b,T,H,H/2),gold,.42,.32)
        for j,(x,y) in enumerate([(.38,.66),(.68,-.33),(.16,.175),(.24,.195)]):
            add(0,f'rivet{i}_{j}',cyl(2.0 if j<2 else 1.2,.8,.38,sign*x*R,sign*y*R,20),'495460')
        for j in range(2):
            a=i*pi+pi*j/2
            add(0,f'web{i}_{j}',bar((10*cos(a),10*sin(a)),(16*cos(a),16*sin(a)),2.4,4,H+2),silver)
    ri,zt,ze=[R*g[k] for k in ['cover_throat_R','cover_entry_z_R','cover_edge_z_R']]
    add(1,'hood',lathe([(ri,zt),(R,ze),(R,ze+2.1),(ri+3,zt+2),(ri+3,zt+13),(ri,zt+13)]),graph,.24,.58)
    add(1,'rim',lathe([(R,ze),(R+1,ze),(R+1,ze+3),(R,ze+3)]),blue)
    add(1,'axle',cyl(5.8,62,27),silver)
    add(1,'bearing',cyl(10,7,zt+1),blue)
    for i in range(3):
        th=pi/6+i*2*pi/3
        add(1,'strut'+str(i),bar((8*cos(th),8*sin(th)),(ri*cos(th),ri*sin(th)),3.6,3,zt+1),silver)
        add(1,'head'+str(i),cyl(2.5,1.8,zt+3,ri*cos(th),ri*sin(th),6),silver)
    # single-start screw; assembly height and diameter relative to disc are illustrative
    D=g['screw_diam_R']*R
    pitch=D*g['screw_pitch_over_D']; a=D*g['screw_core_over_D']/2; L=pitch*g['screw_turns']
    def shaft(mesh):
        return mesh.apply_transform(tm.transformations.rotation_matrix(pi/2,[0,1,0])).apply_translation([5,0,zt+D*.75])
    add(2,'core',shaft(cyl(a,L+17,L/2)),graph)
    add(2,'end_cap',shaft(cyl(D*.52,5,L+4)),graph)
    add(2,'flange',shaft(cyl(D*.47,2,L+1)),blue)
    verts=[];faces=[]
    steps=int(144*g['screw_turns'])
    for i,t in enumerate(np.linspace(0,g['screw_turns']*2*pi,steps+1)):
        for r,z in [(a,-.8),(D/2,-.8),(D/2,.8),(a,.8)]:
            verts.append([r*cos(t),r*sin(t),t*pitch/(2*pi)+z])
        if i:
            for j in range(4):
                u=4*(i-1)+j;v=4*(i-1)+(j+1)%4
                faces.extend([[u,v,v+4],[u,v+4,u+4]])
    f=4*steps
    faces.extend([[0,2,1],[0,3,2],[f,f+1,f+2],[f,f+2,f+3]])
    screw=tm.Trimesh(verts,faces)
    if screw.volume<0:screw.invert()
    add(2,'helix',shaft(screw),blue,.35,.41)
    dest = BASE.parent / "local" / "t100s_mesh"
    dest.mkdir(parents=True, exist_ok=True)
    scene.export(str(dest / "T100S_DS125L.glb"))
    mesh = json.dumps(parts, separators=(",", ":"), allow_nan=False)
    (dest / "assembly.json").write_text(mesh + "\n", encoding="utf8")
    print(dest)


if __name__ == "__main__":
    main()

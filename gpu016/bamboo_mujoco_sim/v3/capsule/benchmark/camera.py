"""Blender 4.3 CPU, no physical trajectory generated here."""
import bpy as b, numpy as np,sys,math,random,os
from mathutils import Vector,Quaternion
from pathlib import Path
b.ops.wm.read_factory_settings(use_empty=True)
S=b.context.scene
root=Path.cwd()
idx=int(os.environ.get('TICK','938'))
mode=os.environ.get('SHOT','wide')
r='R4210033698'
tel=np.load('final/main/'+r+'.npz')
body=Vector(tel['uav_pos'][idx]); cargo=Vector(tel['bundle_pos'][idx])
def obj(name,data):
 o=b.data.objects.new(name,data); S.collection.objects.link(o);return o
def mat(name,col,rough=.58):
 m=b.data.materials.new(name);m.diffuse_color=(*col,1);m.use_nodes=True
 p=m.node_tree.nodes.get('Principled BSDF');p.inputs['Base Color'].default_value=(*col,1);p.inputs['Roughness'].default_value=rough
 return m
def pipe(name,a,z,r,m,parent=None):
 v=Vector(z)-Vector(a)
 n=16; mesh=b.data.meshes.new(name); verts=[(r*math.cos(i*math.pi/8),r*math.sin(i*math.pi/8),h) for h in [-v.length/2,v.length/2] for i in range(16)]
 mesh.from_pydata(verts,[],[(i,(i+1)%n,(i+1)%n+n,i+n) for i in range(n)]+[tuple(reversed(range(n))),tuple(range(n,2*n))])
 o=obj(name,mesh);o.location=(Vector(a)+Vector(z))*.5;o.rotation_mode='QUATERNION';o.rotation_quaternion=v.to_track_quat('Z','Y');o.data.materials.append(m);o.parent=parent
 return o
def asset(name):
 b.ops.object.select_all(action='DESELECT')
 b.ops.import_scene.gltf(filepath='/data/bamboo_econ_20261103/haotian_site/public/models/refined/'+name+'.glb')
 objects=list(b.context.selected_objects)
 return objects
plane=obj('T100 family | geometric surrogate',None)
for o in asset('T100_airframe'):
 if o.parent is None:o.parent=plane;o.location.z-=.49
plane.location=body;plane.rotation_mode='QUATERNION';plane.rotation_quaternion=tel['uav_quat'][idx]
rope=mat('braid',(.73,.31,.026))
chain=tel['sling'][idx].tolist()+[tel['hook'][idx].tolist()]
for a,z in zip(chain,chain[1:]):pipe('sling',a,z,.017,rope)
bundle=obj('Culms',None);bundle.location=cargo;bundle.rotation_mode='QUATERNION';bundle.rotation_quaternion=tel['bundle_quat'][idx]
random.seed(16)
green=[mat('stem',col) for col in [(.14,.205,.038),(.27,.295,.079),(.068,.119,.024),(.19,.21,.043)]]
node=mat('node',(.31,.29,.081));cut=mat('cut',(.64,.42,.18));hole=mat('lumen',(.028,.021,.008));belt=mat('strap',(.15,.045,.012))
for j in range(7):
 y=.166*math.cos(j*math.pi/3) if j else 0;z=.166*math.sin(j*math.pi/3) if j else 0
 x=random.uniform(2.08,2.28);a=random.uniform(-2.29,-2.10)
 pipe('pole',(a,y,z),(x,y,z),.081,random.choice(green),bundle)
 for u in [x,a]:
  d=.003*np.sign(u)
  pipe('end',(u,y,z),(u+d,y,z),.081,cut,bundle);pipe('cavity',(u+d,y,z),(u+2*d,y,z),.062,hole,bundle)
 for u in np.arange(-1.94+random.random()*.27,2.08,.36):pipe('node',(u,y,z),(u+.013,y,z),.084,node,bundle)
for x in [-1.32,1.32]:
 pipe('strap',(x-.042,0,0),(x+.042,0,0),.254,belt,bundle)
 pipe('lash',(x,0,.23),(0,0,.26),.018,rope,bundle)
# actual DEM, projected imagery UV and distance haze
d=np.load('land.npz');X,Y,Z,U,V=[d[k] for k in 'xyzuv'];h,w=Z.shape
ix=np.arange(h*w).reshape(h,w)[:-1,:-1].ravel()
me=b.data.meshes.new('FABDEM')
me.from_pydata(np.stack([X,Y,Z],-1).reshape(-1,3).tolist(),[],np.stack([ix,ix+1,ix+1+w,ix+w],1).tolist())
me.update();me.polygons.foreach_set('use_smooth',np.ones(len(ix),dtype=bool))
u=me.uv_layers.new();uv=np.stack([U,V],-1).reshape(-1,2)[np.stack([ix,ix+1,ix+w+1,ix+w],1).ravel()]
u.data.foreach_set('uv',uv.astype('f').ravel());terrain=obj('Site A',me)
m=mat('Esri World Imagery',(.09,.14,.04));me.materials.append(m)
nodes=m.node_tree.nodes;links=m.node_tree.links
tex=nodes.new('ShaderNodeTexImage');tex.image=b.data.images.load(str(root/'sat.jpg'));tex.extension='CLIP'
bs=nodes.get('Principled BSDF');mix=nodes.new('ShaderNodeMixRGB');mix.inputs[1].default_value=(.042,.083,.042,1)
links.new(tex.outputs[1],mix.inputs[0]);links.new(tex.outputs[0],mix.inputs[2]);links.new(mix.outputs[0],bs.inputs['Base Color']);bs.inputs['Specular IOR Level'].default_value=.09
cloud=nodes.new('ShaderNodeTexNoise');cloud.inputs['Scale'].default_value=840
bump=nodes.new('ShaderNodeBump');bump.inputs['Strength'].default_value=.37;bump.inputs['Distance'].default_value=1.9
links.new(cloud.outputs[0],bump.inputs['Height']);links.new(bump.outputs[0],bs.inputs['Normal'])
def elev(x,y):
 i=(x+1700)/10;j=(y+2000)/10;p,q=int(i),int(j)
 a=i-p;c=j-q
 return float((1-c)*((1-a)*Z[q,p]+a*Z[q,p+1])+c*((1-a)*Z[q+1,p]+a*Z[q+1,p+1]))
# distance-dependent aerial perspective, no geometric displacement
def haze(m,scale):
 ns=m.node_tree.nodes;ls=m.node_tree.links
 view=ns.new('ShaderNodeCameraData');ramp=ns.new('ShaderNodeMapRange');ramp.inputs[1].default_value=25;ramp.inputs[2].default_value=scale;ramp.inputs[4].default_value=.87
 tint=ns.new('ShaderNodeEmission');tint.inputs[0].default_value=(.52,.72,.87,1)
 shader=ns.new('ShaderNodeMixShader')
 ls.new(view.outputs['View Distance'],ramp.inputs[0]);ls.new(ramp.outputs[0],shader.inputs[0]);ls.new(ns.get('Principled BSDF').outputs[0],shader.inputs[1]);ls.new(tint.outputs[0],shader.inputs[2]);ls.new(shader.outputs[0],ns.get('Material Output').inputs[0])
haze(m,950)
trees=asset('living_moso')
group=b.data.collections.new('Illustrative bamboo')
leaf=[mat('canopy',c) for c in [(.078,.16,.036),(.19,.27,.047),(.09,.17,.019),(.048,.11,.024)]]
for l in leaf+green:haze(l,680)
for t in trees:
 if t.type=='MESH':
  for i in range(len(t.data.materials)):t.data.materials[i]=leaf[i%4] if i<4 else green[0]
 for coll in list(t.users_collection):coll.objects.unlink(t)
 group.objects.link(t)
for k in range(int(os.environ.get('TREES','1000'))):
 x=random.uniform(body.x-175,body.x+45);y=random.uniform(-45,140)
 if abs(y)<9 or y<-.62*abs(x-body.x)-8:continue
 ob=obj('Bamboo',None);ob.instance_type='COLLECTION';ob.instance_collection=group;ob.location=(x,y,elev(x,y)-.3)
 ob.scale=(random.uniform(.86,1.52),)*3;ob.rotation_euler=(random.uniform(-.15,.15),0,random.random()*6.28)
cam=obj('Lens',b.data.cameras.new('Camera'));S.camera=cam
if mode=='slope':target=(body+cargo)*.5;off=Vector((-16,-32,11));lens=43
if mode=='wide':target=(body+cargo)*.5;off=Vector((21,-29,1.1));lens=44
if mode=='air':target=body-Vector((0,0,.18));off=Vector((4.1,-5.8,1.25));lens=56
if mode=='load':target=cargo;off=Vector((5,-7,.9));lens=55
if mode=='valley':target=(body+cargo)*.5;off=Vector((36,-32,3));lens=43
cam.location=target+off;cam.rotation_euler=(-off).to_track_quat('-Z','Y').to_euler();cam.data.lens=lens;cam.data.clip_end=6000
cam.data.dof.use_dof=True;cam.data.dof.focus_distance=off.length;cam.data.dof.aperture_fstop=2.1 if mode in ['air','load'] else 9
world=b.data.worlds.new('Sky');S.world=world;world.use_nodes=True
bg=world.node_tree.nodes['Background'];bg.inputs[0].default_value=(.85,1.13,1.44,1);bg.inputs[1].default_value=.68
sun=obj('Sun',b.data.lights.new('Sun','SUN'));sun.data.energy=8.5;sun.data.angle=.065;sun.data.color=(1,.854,.66);sun.rotation_euler=Vector((-.69,.35,-.57)).to_track_quat('-Z','Y').to_euler()
S.render.engine='CYCLES';S.cycles.device='CPU';S.cycles.samples=int(os.environ.get('SAMPLES','5'));S.cycles.max_bounces=3;S.cycles.use_denoising=True
S.view_settings.look='AgX - Medium High Contrast'
S.render.resolution_x=int(os.environ.get('WIDTH','1000'));S.render.resolution_y=round(S.render.resolution_x*9/16);S.render.resolution_percentage=100
S.render.filepath=str(root/f'{mode}_{idx}.png')
b.ops.render.render(write_still=True)

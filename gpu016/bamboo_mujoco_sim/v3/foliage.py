import bpy as b,random,math
from mathutils import Vector
b.ops.wm.read_factory_settings(use_empty=True)
s=b.context.scene
b.ops.import_scene.gltf(filepath='/data/bamboo_econ_20261103/haotian_site/public/models/refined/living_moso.glb')
o=list(b.context.selected_objects);group=b.data.collections.new('stand')
for t in o:
 for c in list(t.users_collection):c.objects.unlink(t)
 group.objects.link(t)
 if t.type=='MESH':
  for j in range(len(t.data.materials)):
   m=b.data.materials.new('leaf')
   m.diffuse_color=([(.05,.13,.018),(.19,.36,.048),(.14,.24,.031),(.074,.173,.027),(.09,.135,.03),(.14,.20,.03),(.18,.21,.06)][j%7])+(1,)
   t.data.materials[j]=m
random.seed(51)
for i in range(27):
 t=b.data.objects.new('bamboo',None);s.collection.objects.link(t);t.instance_type='COLLECTION';t.instance_collection=group
 t.location=(random.uniform(-1.5,1.5),random.uniform(-1,1),0)
 t.rotation_euler=(random.uniform(-.13,.13),random.uniform(-.16,.16),random.uniform(-3,3));t.scale=(random.uniform(.69,1.05),)*3
s.world=b.data.worlds.new('ambient');s.world.color=(.62,.73,.82)
b.ops.object.light_add(type='SUN',location=(0,-2,20));sun=b.context.object;sun.data.energy=4.4;sun.rotation_euler=(.54,-.22,.2)
b.ops.object.camera_add(location=(0,-18,9));cam=b.context.object;s.camera=cam;cam.rotation_euler=(Vector((0,0,5.8))-cam.location).to_track_quat('-Z','Y').to_euler();cam.data.type='ORTHO';cam.data.ortho_scale=13
s.render.engine='CYCLES';s.cycles.samples=5;s.cycles.max_bounces=2;s.render.film_transparent=True;s.render.resolution_x=384;s.render.resolution_y=512;s.render.resolution_percentage=100
s.render.filepath='//stand.png'
import os
s.render.filepath=os.path.abspath('stand.png');b.ops.render.render(write_still=True)

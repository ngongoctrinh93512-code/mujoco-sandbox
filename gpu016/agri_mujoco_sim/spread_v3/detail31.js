  const alloy=new THREE.MeshStandardMaterial({color:0xa3b2b6,roughness:.64,metalness:.3});
  function strut(a,b,r,mat){
    const from=new THREE.Vector3(...a),to=new THREE.Vector3(...b),vec=to.clone().sub(from);
    const m=new THREE.Mesh(new THREE.CylinderGeometry(r,r,vec.length(),10),mat);
    m.position.copy(from).lerp(to,.5);m.quaternion.setFromUnitVectors(new THREE.Vector3(0,1,0),vec.normalize());droneGrp.add(m);return m
  }
  for(const sign of [-1,1]){
    for(const end of [-1,1])strut([end*.31,-.08,sign*.28],[end*.36,-.77,sign*.46],.034,alloy);
    strut([-.58,-.77,sign*.46],[.58,-.77,sign*.46],.042,bodyMat);
    strut([-.38,.08,sign*.39],[.38,.08,sign*.39],.04,accMat);
    for(const side of [-1,1]){
      const x=side*.813,z=sign*.813;
      strut([x,-.04,z],[x,.25,z],.102,bodyMat);
      strut([x,.239,z],[x,.275,z],.084,accMat);
      strut([x,.055,z],[x,.087,z],.108,new THREE.MeshBasicMaterial({color:side>0?0x47ffc0:0xff5240}));
    }
  }
  strut([-.23,.34,0],[.23,.34,0],.09,bodyMat);
  for(const x of [-.29,.29])strut([x,.285,-.23],[x,.285,.23],.036,alloy);
  const shadow=new THREE.Mesh(new THREE.CircleGeometry(1.32,32),new THREE.MeshBasicMaterial({color:0x07190f,transparent:true,opacity:.23,depthWrite:false}));
  shadow.rotation.x=-Math.PI/2;glScene.add(shadow);droneGrp.userData.shadow=shadow;

let spatial3d = null, spatial3dFailed = false;
function draw3D(data, air, width, height) {
  const mode=$('scene3d').value;
  if (!data.cloud && mode==='off') return;
  try {
    if (!spatial3d && !spatial3dFailed) {
      const renderer=new THREE.WebGLRenderer({alpha:true,antialias:true});
      renderer.setPixelRatio(1); renderer.setClearColor(0x03101c, 0);
      renderer.domElement.style.cssText='position:absolute;inset:0;width:100%;height:100%;pointer-events:none';
      const scene=new THREE.Scene(), camera=new THREE.PerspectiveCamera(48,1,.01,100);
      camera.position.z=4;
      const cube=new THREE.Mesh(new THREE.BoxGeometry(.8,.8,.8),new THREE.MeshNormalMaterial({wireframe:true}));
      scene.add(cube);
      const cloud=new THREE.Points(new THREE.BufferGeometry(),new THREE.PointsMaterial({size:.025,vertexColors:true}));
      scene.add(cloud);
      const avatar=new THREE.LineSegments(new THREE.BufferGeometry(),new THREE.LineBasicMaterial({color:0x8bf5e4}));
      scene.add(avatar); spatial3d={renderer,scene,camera,cube,cloud,avatar};
    }
    if (!spatial3d) return;
    const {renderer,scene,camera,cube,cloud,avatar}=spatial3d;
    renderer.setSize(width,height,false);camera.aspect=width/height;camera.updateProjectionMatrix();
    cube.visible=mode==='cube';cloud.visible=!!data.cloud;avatar.visible=mode==='avatar' && !!data.pose;
    if (data.cloud) {
      const vertices=[],colors=[];
      data.cloud.forEach((row,y)=>row.forEach((v,x)=>{
        const z=v/255;vertices.push((($('mirror').checked ? 1-x/63 : x/63)-.5)*3, (.5-y/47)*2.2, z*1.2-.6);
        colors.push(z, .3+z*.5, 1-z*.6);
      }));
      cloud.geometry.dispose();cloud.geometry=new THREE.BufferGeometry();
      cloud.geometry.setAttribute('position',new THREE.Float32BufferAttribute(vertices,3));
      cloud.geometry.setAttribute('color',new THREE.Float32BufferAttribute(colors,3));
      cloud.rotation.y=-.25;
    }
    if (cube.visible) {
      const hands=(air?.hands || []).filter(h=>{
        const p=h.points; if (!p || p.length<21) return false;
        const dist=(a,b)=>Math.hypot((p[a][0]-p[b][0])*width,(p[a][1]-p[b][1])*height);
        return dist(4,8)<.32*dist(5,17);
      });
      if (hands.length) {
        const p=hands[0].points[8];cube.position.set((($('mirror').checked ? 1-p[0] : p[0])-.5)*3,(.5-p[1])*2,0);
        if (hands.length>=2) {
          const q=hands[1].points[8], scale=Math.max(.3,Math.min(2,Math.hypot(p[0]-q[0],p[1]-q[1])*3));
          cube.scale.setScalar(scale);
        }
      }
      cube.rotation.y+=.012;cube.rotation.x+=.007;
    }
    if (avatar.visible) {
      const p=data.pose, verts=[];
      for (const [a,b] of [[11,12],[11,13],[13,15],[12,14],[14,16],[11,23],[12,24],[23,24],[23,25],[25,27],[24,26],[26,28],[0,11],[0,12]]) {
        if (!p[a] || !p[b] || p[a][3]<.5 || p[b][3]<.5) continue;
        for (const i of [a,b]) verts.push((($('mirror').checked ? 1-p[i][0] : p[i][0])-.5)*3,(.5-p[i][1])*2,-p[i][2]);
      }
      avatar.geometry.dispose();avatar.geometry=new THREE.BufferGeometry();
      avatar.geometry.setAttribute('position',new THREE.Float32BufferAttribute(verts,3));
    }
    marks.append(renderer.domElement);renderer.render(scene,camera);
  } catch(e) { spatial3dFailed=true; text('spatialStatus','3D unavailable: '+e.message); }
}

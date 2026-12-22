import {actorMaterial} from "./field_detail.js";
import {geometry as modelGeometry,rotorPose} from "./model_loader.js";
import {NEAR_RADIUS} from "./city_tiles.js";

export const PROP_DRAW=Object.freeze({near:30,far:NEAR_RADIUS,nearCap:12,farCap:48,every:400,cell:32});

const cellOf=(x,z)=>Math.floor(x/PROP_DRAW.cell)+":"+Math.floor(z/PROP_DRAW.cell);

function bucketed(props){
  const cells=new Map();
  for(const p of props){
    const key=cellOf(p.x,p.z);
    if(!cells.has(key))cells.set(key,[]);
    cells.get(key).push(p);
  }
  return cells;
}

function gapsNear(cells,points){
  const gaps=new Map(),{far,cell}=PROP_DRAW;
  for(const {x,z,y=0} of points){
    if(!Number.isFinite(x)||!Number.isFinite(z))continue;
    for(let i=Math.floor((x-far)/cell);i<=Math.floor((x+far)/cell);i++)for(let j=Math.floor((z-far)/cell);j<=Math.floor((z+far)/cell);j++)
      for(const p of cells.get(i+":"+j)??[]){
        const gap=Math.hypot(p.x-x,p.z-z,Math.max(0,y-p.base-p.h));
        if(gap<=far&&gap<(gaps.get(p)??Infinity))gaps.set(p,gap);
      }
  }
  return gaps;
}

export function tiersFor(gaps){
  const models=new Map();
  for(const [prop,gap] of [...gaps].sort((a,b)=>a[1]-b[1])){
    if(!models.has(prop.model))models.set(prop.model,{near:[],far:[]});
    const {near,far}=models.get(prop.model);
    if(gap<=PROP_DRAW.near&&near.length<PROP_DRAW.nearCap)near.push(prop);
    else if(far.length<PROP_DRAW.farCap)far.push(prop);
  }
  return models;
}

export function propLayer(T,parent,props,{load,scale,now=()=>performance.now()}){
  const group=new T.Group(),cells=bucketed(props),files=new Map(),meshes=new Map(),pose=new T.Object3D(),spin=rotorPose(T);
  const material=actorMaterial(T),stats={props:props.length,drawn:0,calls:0,triangles:0};
  let released=false,last=-Infinity,changed=false;
  group.name="City props";
  parent.add(group);
  function geometryFor(file){
    if(!files.has(file)){
      files.set(file,null);
      load(file).then(data=>{
        if(released)return;
        files.set(file,modelGeometry(T,data));
        changed=true;
      },()=>{});
    }
    return files.get(file);
  }
  function meshFor(file,count,tier){
    const held=meshes.get(file);
    if(held&&held.instanceMatrix.count>=count)return held;
    const geometry=geometryFor(file);
    if(!geometry)return null;
    if(held){held.removeFromParent();held.dispose();}
    const mesh=new T.InstancedMesh(geometry,material,Math.ceil(count/8)*8);
    mesh.name="City props "+file;
    mesh.frustumCulled=false;
    mesh.receiveShadow=true;
    mesh.castShadow=tier==="near";
    group.add(mesh);
    meshes.set(file,mesh);
    return mesh;
  }
  const matrixOf=p=>{
    pose.position.set(p.x,p.base,p.z);
    pose.rotation.set(0,-p.yaw,0);
    pose.scale.setScalar(scale);
    pose.updateMatrix();
    return pose.matrix;
  };
  function fill(file,matrices,tier){
    const mesh=meshFor(file,matrices.length,tier);
    if(!mesh)return;
    matrices.forEach((matrix,i)=>mesh.setMatrixAt(i,matrix));
    mesh.count=matrices.length;
    mesh.visible=true;
    mesh.instanceMatrix.needsUpdate=true;
    stats.calls++;
    stats.drawn+=matrices.length;
    stats.triangles+=matrices.length*mesh.geometry.index.count/3;
  }
  function draw(points){
    const wanted=new Map(),add=(file,tier,matrix)=>{
      if(!wanted.has(file))wanted.set(file,{tier,matrices:[]});
      wanted.get(file).matrices.push(matrix.clone());
    };
    for(const tiers of tiersFor(gapsNear(cells,points)).values())for(const tier of ["near","far"])for(const p of tiers[tier]){
      const whole=matrixOf(p).clone();
      add(p.files[tier],tier,whole);
      for(const hub of p.rotor?.hubs??[])add(p.rotor.files[tier],tier,spin(hub).premultiply(whole));
    }
    Object.assign(stats,{drawn:0,calls:0,triangles:0});
    for(const [file,mesh] of meshes)if(!wanted.has(file))mesh.visible=false;
    for(const [file,{tier,matrices}] of wanted)fill(file,matrices,tier);
  }
  return {group,stats,
    focus(points){
      const time=now();
      if(!changed&&time-last<PROP_DRAW.every)return;
      last=time;
      changed=false;
      draw(points);
    },
    release(){
      released=true;
      for(const mesh of meshes.values())mesh.dispose();
      for(const geometry of files.values())geometry?.dispose();
      material.dispose();
      group.removeFromParent();
    }};
}

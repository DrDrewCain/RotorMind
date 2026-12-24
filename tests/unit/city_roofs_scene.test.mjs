import test from "node:test";
import assert from "node:assert/strict";
import * as T from "../../data/robots-10/three.module.min.js";
import {citySiteOf} from "../../scripts/city_scene.js";
import {drawnSolids,gridAt,insideRings,seeded} from "../../scripts/city_layer.js";
import {roofHeight} from "../../scripts/city_roofs.js";
import {facadeMaterial} from "../../scripts/city_facade.js";
import {readCity} from "./city_file.mjs";

const site=citySiteOf(readCity("munich"),{city:{slug:"munich",area:0},seed:7,label:"Munich"},null),area=site.city;
const root=new T.Group(),release=area.build(T,root);
root.updateMatrixWorld(true);
const meshes=[];
root.traverse(o=>{if(o.isMesh&&o.name.startsWith("City buildings"))meshes.push(o);});
const {outlines,parts}=drawnSolids(area,area.hidden),solids=[...outlines,...parts];

function trianglesOf(mesh){
  const p=mesh.geometry.getAttribute("position").array,n=mesh.geometry.getAttribute("normal").array,top=mesh.geometry.getAttribute("facadeTop").array,facade=mesh.geometry.getAttribute("facade").array,out=[];
  for(let v=0;v<p.length/3;v+=3)out.push({at:[0,1,2].map(k=>[...p.subarray((v+k)*3,(v+k)*3+3)]),normal:[...n.subarray(v*3,v*3+3)],top:top[v],glass:facade[v*4+2]});
  return out;
}

const triangles=meshes.flatMap(trianglesOf);

test("every drawn triangle faces the way its normal points",()=>{
  let turned=0;
  for(const {at:[a,b,c],normal} of triangles){
    const u=b.map((v,i)=>v-a[i]),w=c.map((v,i)=>v-a[i]),n=[u[1]*w[2]-u[2]*w[1],u[2]*w[0]-u[0]*w[2],u[0]*w[1]-u[1]*w[0]],size=Math.hypot(...n);
    if(size<1e-3)continue;
    if((n[0]*normal[0]+n[1]*normal[1]+n[2]*normal[2])/size<.98)turned++;
  }
  assert.ok(turned<triangles.length*1e-4,turned+" of "+triangles.length);
});

test("a ray from above lands on the roof the physics uses, below the height map",()=>{
  const random=seeded(9),ray=new T.Raycaster(),down=new T.Vector3(0,-1,0),[x0,x1,z0,z1]=area.extent;
  const middles=solids.filter(f=>f.roof).map(f=>f.roof.faces[0].ring.reduce(([a,b],[c,d],_,l)=>[a+c/l.length,b+d/l.length],[0,0]));
  const mapped=middles.filter(([x,z])=>x>x0&&x<x1&&z>z0&&z<z1);
  let seen=0;
  for(let k=0;k<400;k++){
    const [x,z]=mapped[Math.floor(random()*mapped.length)];
    ray.set(new T.Vector3(x,400,z),down);
    const hit=ray.intersectObjects(meshes,false)[0];
    assert.ok(hit,"nothing drawn at "+x+","+z);
    const there=solids.filter(g=>insideRings(g.rings,x,z)),wanted=Math.max(...there.map(g=>g.roof?roofHeight(g.roof,x,z)??-1:g.h));
    assert.ok(Math.abs(hit.point.y-wanted)<2e-3,"drawn "+hit.point.y+" planned "+wanted);
    assert.ok(gridAt(area.world.heights,x,z)>=hit.point.y-1e-3);
    seen++;
  }
  assert.equal(seen,400);
});

test("roof slopes are marked with their covering and carry no windows",()=>{
  const slopes=triangles.filter(t=>t.top<0);
  assert.ok(slopes.length>5000);
  assert.ok(slopes.every(t=>[-1,-2,-3].includes(t.top)&&t.glass===0&&t.normal[1]>0));
  const steep=slopes.filter(t=>t.normal[1]<.5);
  assert.ok(steep.length>0,"some mansard slopes are steeper than the wall limit");
});

test("roofs add no draw calls and pick their own building",()=>{
  assert.ok(meshes.length<=8,String(meshes.length));
  const f=solids.find(g=>g.roof&&!g.of),[x,z]=f.roof.faces[0].ring[0],ray=new T.Raycaster(new T.Vector3(x,400,z),new T.Vector3(0,-1,0));
  const hit=ray.intersectObjects(meshes,false)[0];
  assert.ok(hit===undefined||hit.object.userData.pick(hit)!==null);
  release();
});

test("the facade shader tells pitched roofs from walls by their mark, not their slope",()=>{
  const material=facadeMaterial(T,{value:0},.25,null),program={uniforms:{},vertexShader:"#include <begin_vertex>",fragmentShader:"#include <color_fragment>\n#include <roughnessmap_fragment>\n#include <emissivemap_fragment>"};
  material.onBeforeCompile(program);
  assert.match(program.fragmentShader,/float cityPitch=step\(cityFacadeTop,-\.5\);/);
  assert.match(program.fragmentShader,/float cityWall=\(1\.-step\(\.5,abs\(cityFacadeNormal\.y\)\)\)\*\(1\.-cityPitch\);/);
});

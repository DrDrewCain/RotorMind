import test from "node:test";
import assert from "node:assert/strict";
import {readFileSync} from "node:fs";
import * as T from "../../data/robots-10/three.module.min.js";
import {loadCitySite} from "../../scripts/city_scene.js";
import {prepareSite} from "../../scripts/world_setup.js";
import {propLayer,tiersFor} from "../../scripts/prop_layer.js";
import {STREET_PARTS} from "../../scripts/street_parts.js";
import {readCity} from "./city_file.mjs";
import {withStreetParts,withoutStreetParts} from "./street_part_library.mjs";

const layer=readCity("berlin"),models=new URL("../../assets/models/",import.meta.url);
const real=JSON.parse(readFileSync(new URL("manifest.json",models))),stand=real.models.find(m=>m.family==="street"&&!Object.values(STREET_PARTS).includes(m.name));
globalThis.fetch=async url=>{
  const path=String(url);
  if(path.startsWith("/city/"))return {ok:true,status:200,json:async()=>layer};
  return {ok:true,status:200,json:async()=>JSON.parse(readFileSync(new URL(stand.file,models)))};
};
const settle=()=>new Promise(done=>setTimeout(done,60));
async function drawn(manifest){
  const site=prepareSite(await loadCitySite({city:{slug:"berlin",area:0},seed:7,label:"Berlin"},manifest),manifest),root=new T.Group();
  return {site,root,release:site.city.build(T,root)};
}
const dressed=await drawn(withStreetParts(real)),plain=await drawn(withoutStreetParts(real));
test.after(()=>[dressed,plain].forEach(({release})=>release()));

const named=(root,name)=>{const out=[];root.traverse(o=>{if(o.isMesh&&o.name.startsWith(name))out.push(o);});return out;};
async function lookAt({site},{x,z}){
  for(let k=0;k<60;k++){site.city.focus([{x,y:1,z}]);if(k<2)await settle();}
}

test("street parts are drawn as instances over every painted street layer",async()=>{
  const ramp=dressed.site.streetParts.find(p=>p.kind==="ramp");
  await lookAt(dressed,ramp);
  await settle();
  await lookAt(dressed,ramp);
  const parts=named(dressed.root,"City street parts").filter(m=>m.visible),offsets=[];
  dressed.root.traverse(o=>{if(o.isMesh&&!parts.includes(o)&&o.material.polygonOffset)offsets.push(o.material.polygonOffsetUnits);});
  assert.ok(parts.length>0&&dressed.site.city.drawnParts().drawn>0);
  assert.ok(parts.every(m=>m.isInstancedMesh&&m.material.polygonOffset&&m.material.polygonOffsetUnits<Math.min(...offsets)));
  assert.equal(named(dressed.root,"City props").some(m=>m.material.polygonOffset),false);
  assert.equal(plain.site.city.drawnParts(),null);
});

test("street parts are drawn in full only close by",()=>{
  const part={model:"ramp",x:0,z:0,base:0,w:.7,d:.3,h:.04,yaw:0,files:{near:"near",far:"far"}},wantedAt=(x,options)=>{
    const own=propLayer(T,new T.Group(),[part],{load:async()=>{throw Error("no files");},scale:.25,...options});
    own.focus([{x,y:0,z:0}]);
    own.release();
    return own.wanted;
  };
  assert.deepEqual([5,20,38].map(x=>wantedAt(x,{near:10})),[["near"],["far"],["far"]]);
  assert.deepEqual(wantedAt(20),["near"]);
});

test("a long row of parts is drawn to its end",()=>{
  const row=Array.from({length:50},(_,i)=>({model:"kerb",x:i*.6,z:0,base:0,w:.45,d:.06,h:.24,yaw:0,files:{near:"near",far:"far"}}));
  const drawn=options=>[...tiersFor(new Map(row.map(p=>[p,p.x])),options).values()].reduce((t,{near,far})=>t+near.length+far.length,0);
  assert.equal(drawn({near:10,farCap:64}),50);
  assert.equal(drawn(),44);
});

test("the drawn kerb is open where a dropped kerb stands and whole without it",async()=>{
  const {kerb}=dressed.site.streetParts.find(p=>p.kind==="ramp"),s=dressed.site.city.scale;
  await lookAt(dressed,kerb);
  await lookAt(plain,kerb);
  const over=({root})=>named(root,"City kerbs and tree pits").reduce((count,mesh)=>{
    const at=mesh.geometry.getAttribute("position"),ray=new T.Raycaster(new T.Vector3(kerb.x,2,kerb.z),new T.Vector3(0,-1,0));
    mesh.updateMatrixWorld(true);
    return count+(at?ray.intersectObject(mesh).filter(h=>Math.abs(h.point.y-.14*s)<1e-3).length:0);
  },0);
  assert.equal(over(dressed),0);
  assert.ok(over(plain)>0);
});

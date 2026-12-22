import test from "node:test";
import assert from "node:assert/strict";
import {readFileSync} from "node:fs";
import * as T from "../../data/robots-10/three.module.min.js";
import {loadCitySite} from "../../scripts/city_scene.js";
import {prepareSite} from "../../scripts/world_setup.js";
import {PROP_DRAW,propLayer,tiersFor} from "../../scripts/prop_layer.js";
import {readCity} from "./city_file.mjs";

const layer=readCity("berlin"),models=new URL("../../assets/models/",import.meta.url);
const manifest=JSON.parse(readFileSync(new URL("manifest.json",models)));
const fetched=[];
globalThis.fetch=async url=>{
  const path=String(url);
  if(path.startsWith("/city/"))return {ok:true,status:200,json:async()=>layer};
  if(!path.startsWith("/models/"))return {ok:false,status:404,json:async()=>null};
  fetched.push(path);
  return {ok:true,status:200,json:async()=>JSON.parse(readFileSync(new URL(path.slice("/models/".length),models)))};
};
const settle=()=>new Promise(done=>setTimeout(done,60));
const site=prepareSite(await loadCitySite({city:{slug:"berlin",area:0},seed:7,label:"Berlin"},manifest),manifest);
const root=new T.Group(),release=site.city.build(T,root);
const layerOf=()=>root.getObjectByName("City props");

test("props are fetched and drawn as instances only where the view is",async()=>{
  const before=fetched.filter(f=>f.includes("craft_")).length,prop=site.props.find(p=>p.on==="kerb");
  assert.equal(before,0);
  site.city.focus([{x:prop.x,y:1,z:prop.z}]);
  await settle();
  site.city.focus([{x:prop.x,y:1,z:prop.z}]);
  const stats=site.city.drawnProps(),shown=layerOf().children.filter(m=>m.visible);
  assert.ok(stats.drawn>0&&shown.length===stats.calls);
  assert.ok(shown.every(m=>m.isInstancedMesh&&!Array.isArray(m.material)));
  const near=shown.find(m=>m.name.endsWith(prop.files.near)),at=new T.Matrix4(),spot=new T.Vector3();
  near.getMatrixAt(0,at);
  spot.setFromMatrixPosition(at);
  assert.ok(Math.hypot(spot.x-prop.x,spot.y-prop.base,spot.z-prop.z)<1e-4);
});

test("an aircraft on a helipad is drawn with every rotor on its hub",async()=>{
  const craft=site.props.find(p=>p.on==="pad"),group=new T.Group(),load=async file=>JSON.parse(readFileSync(new URL(file,models)));
  const own=propLayer(T,group,[craft],{load,scale:site.city.scale});
  own.focus([craft]);
  await settle();
  own.focus([craft]);
  const rotor=own.group.children.find(m=>m.name.endsWith(craft.rotor.files.near)),at=new T.Matrix4(),spot=new T.Vector3();
  assert.equal(rotor.count,craft.rotor.hubs.length);
  craft.rotor.hubs.forEach((hub,i)=>{
    rotor.getMatrixAt(i,at);
    spot.setFromMatrixPosition(at);
    const reach=Math.hypot(hub.x,hub.z)*site.city.scale;
    assert.ok(Math.abs(Math.hypot(spot.x-craft.x,spot.z-craft.z)-reach)<1e-4);
    assert.ok(Math.abs(spot.y-craft.base-hub.y*site.city.scale)<1e-4);
  });
  own.release();
  assert.equal(group.children.length,0);
});

test("a small prop is dropped sooner than a large one",()=>{
  const own=propLayer(T,new T.Group(),[{model:"bin",x:0,z:0,base:0,w:.15,d:.15,h:.25,yaw:0,files:{near:"bin",far:"bin"}},{model:"crane",x:0,z:0,base:0,w:14,d:1,h:8,yaw:0,files:{near:"crane",far:"crane"}}],
    {load:async()=>{throw Error("no files");},scale:.25,now:(t=>()=>t+=1e4)(0)});
  const wantedAt=x=>{own.focus([{x,y:0,z:0}]);return [...own.wanted];};
  assert.deepEqual(wantedAt(20),["bin","crane"]);
  assert.deepEqual(wantedAt(60),["crane"]);
  assert.deepEqual(wantedAt(PROP_DRAW.far+1),[]);
  own.release();
});

test("every roof unit in range is drawn, as its model or as a plain block",async()=>{
  const own=propLayer(T,new T.Group(),site.props,{load:async file=>JSON.parse(readFileSync(new URL(file,models))),scale:site.city.scale,now:(t=>()=>t+=1e4)(0)});
  const at={x:site.start[0],y:2,z:site.start[1]},gap=p=>Math.hypot(p.x-at.x,p.z-at.z);
  const near=site.props.filter(p=>p.on==="plant"&&gap(p)<=PROP_DRAW.far);
  const blocks=()=>own.group.getObjectByName("City roof units");
  own.focus([at]);
  assert.equal(blocks().count,near.length);
  await settle();
  own.focus([at]);
  const spots=new Set(),matrix=new T.Matrix4(),spot=new T.Vector3();
  for(const mesh of own.group.children.filter(m=>m.visible))for(let i=0;i<mesh.count;i++){
    mesh.getMatrixAt(i,matrix);
    spot.setFromMatrixPosition(matrix);
    spots.add(spot.x.toFixed(2)+":"+spot.z.toFixed(2));
  }
  assert.ok(near.length>100&&blocks().count<near.length);
  assert.ok(near.every(p=>spots.has(p.x.toFixed(2)+":"+p.z.toFixed(2))));
  own.release();
});

test("each kind is capped in both tiers",()=>{
  const gaps=new Map(Array.from({length:200},(_,i)=>[{model:"a",i},i/4])),{near,far}=tiersFor(gaps).get("a");
  assert.deepEqual([near.length,far.length],[PROP_DRAW.nearCap,PROP_DRAW.farCap]);
});

test("the layer empties away from every prop and goes with its scene",()=>{
  const own=propLayer(T,new T.Group(),site.props,{load:async()=>{throw Error("nothing should load");},scale:1});
  own.focus([{x:1e5,y:0,z:1e5}]);
  assert.equal(own.stats.drawn,0);
  own.release();
  release();
  assert.equal(layerOf(),undefined);
});

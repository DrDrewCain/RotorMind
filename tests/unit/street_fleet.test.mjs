import test from "node:test";
import assert from "node:assert/strict";
import {existsSync,readFileSync} from "node:fs";
import * as T from "../../data/robots-10/three.module.min.js";
import {STREET_MODELS,streetLayer,streetModelsFor} from "../../scripts/ground.js";
import {CARS} from "../../scripts/city_life.js";
import {geometry} from "../../scripts/model_loader.js";

const models=new URL("../../assets/models/",import.meta.url),read=name=>JSON.parse(readFileSync(new URL(name+".json",models)));
const manifest=read("manifest"),boxOf=name=>manifest.models.find(m=>m.name===name).box;
const materials=data=>data.parts.map(p=>{const m=new T.MeshStandardMaterial();m.userData.family=p.material;return m;});
const assets=new Map(STREET_MODELS.filter(name=>existsSync(new URL(name+".json",models))).map(name=>{const data=read(name);return [name,{geometry:geometry(T,data),materials:materials(data)}];}));
const cars=CARS.flatMap(([kind,count])=>Array.from({length:count},(_,i)=>({kind,paint:i,way:"w",pose:{x:i,z:0,yaw:0}})));
const life={cars,walkers:[],signalsNear:()=>[],time:0};
const drawnWith=held=>{
  const layer=streetLayer(T,{parent:new T.Group(),life,assets:held,solid:()=>false,scale:.25});
  layer.draw([],1);
  return layer.group.children.filter(m=>m.isInstancedMesh&&m.name.startsWith("Mapped street"));
};

test("every car is drawn once, with several models on the street",()=>{
  const fleets=drawnWith(assets);
  assert.equal(fleets.reduce((sum,m)=>sum+m.count,0),cars.length);
  assert.ok(new Set(fleets.map(m=>m.userData.model)).size>=14,fleets.map(m=>m.userData.model).join(" "));
});

test("a variant is no longer or wider than the lane room its kind takes",()=>{
  for(const [kind,,length,half] of CARS)for(const name of streetModelsFor(kind)){
    const [w,d]=boxOf(name);
    assert.ok(w<=length+.2&&d<=2*half+.3,name+" is "+w+" by "+d+" m in a lane slot of "+length+" by "+2*half);
  }
});

test("without the variants the street keeps its first five vehicles",()=>{
  const names=["city_hatchback","city_taxi","city_van","city_truck","city_bus"],fleets=drawnWith(new Map(names.map(n=>[n,assets.get(n)])));
  assert.deepEqual(fleets.map(m=>m.userData.model).sort(),[...names].sort());
  assert.equal(fleets.reduce((sum,m)=>sum+m.count,0),cars.length);
});

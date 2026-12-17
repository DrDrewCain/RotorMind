import test from "node:test";
import assert from "node:assert/strict";
import {readFileSync} from "node:fs";
import {gunzipSync} from "node:zlib";
import {createHash} from "node:crypto";
import {citySite} from "../../scripts/city_layer.js";
import {placeChargers} from "../../scripts/energy.js";
import {placeDeliveryPoints} from "../../scripts/delivery.js";
import {createDrone} from "../../scripts/drone.js";
import * as LW from "../../scripts/living_world.js";

const T=await import("../../data/robots-10/three.module.min.js");
const manifest=JSON.parse(readFileSync(new URL("../../assets/models/manifest.json",import.meta.url)));
const layer=JSON.parse(gunzipSync(readFileSync(new URL("../../assets/cities/chicago-downtown.json.gz",import.meta.url))));
const chicago=()=>placeDeliveryPoints(placeChargers(citySite(layer,{manifest,label:"Chicago"})));

function fleetIn(site,extra){
  const unit=new T.BoxGeometry(1,1,1);
  const paint=color=>color instanceof T.Material?color:new T.MeshBasicMaterial({color});
  const block=(parent,x,y,z,w,h,d,color)=>{const m=new T.Mesh(unit,paint(color));m.position.set(x,y,z);m.scale.set(w,h,d);parent.add(m);return m;};
  const cyl=(parent,x,y,z,r,h,color)=>{const m=new T.Mesh(new T.CylinderGeometry(r,r,h,8),paint(color));m.position.set(x,y,z);parent.add(m);return m;};
  globalThis.document={createElement:()=>({width:0,height:0,getContext:()=>({fillStyle:"",fillRect(){}})})};
  const drone=createDrone({T,block,cyl,scene:new T.Scene(),site,pose:{x:site.start[0],y:0,z:site.start[1],yaw:0},random:LW.rng(LW.hash(site.seed,"parcels")),
    record:()=>{},report:()=>{},asset:null,chargerAsset:()=>null,count:6,...extra});
  delete globalThis.document;
  drone.ledger={record:()=>({accepted:true}),enrol:()=>{}};
  return drone;
}

function steadyClock(run,step=()=>.25){
  const real=performance.now;
  let spent=0;
  performance.now=()=>spent+=step();
  try{return run();}finally{performance.now=real;}
}

function trace(make,seconds){
  return steadyClock(()=>{
    const drone=make(),hash=createHash("sha256"),blank=new Uint8ClampedArray(160*96*4);
    for(let n=0;n<seconds*60;n++){
      drone.tick(1/60);
      if(drone.scanning)drone.observe(blank,160,96);
      if(n%60===59)hash.update(drone.poses.map(p=>[p.x,p.y,p.z].map(v=>v.toFixed(6)).join(",")).join(";"));
    }
    return hash.digest("hex");
  });
}

test("nobody is asked about the ground in an ordinary minute of a busy city",()=>{
  let asked=0;
  trace(()=>fleetIn(chicago(),{bodies:()=>{asked++;return [];}}),60);
  assert.equal(asked,0);
});

test("a scene without people, or with people far away, flies the same seed exactly as before",()=>{
  const before=trace(()=>fleetIn(chicago(),{}),120);
  assert.equal(trace(()=>fleetIn(chicago(),{}),120),before);
  assert.equal(trace(()=>fleetIn(chicago(),{bodies:()=>[]}),120),before);
  assert.equal(trace(()=>fleetIn(chicago(),{bodies:()=>[{x:1e6,z:1e6}]}),120),before);
});

test("a drone told to charge while its way is not found asks the page's list through createDrone",()=>{
  let asked=0,held=false;
  steadyClock(()=>{
    const drone=fleetIn(chicago(),{bodies:()=>{asked++;return [];}}),blank=new Uint8ClampedArray(160*96*4);
    for(let n=0;n<50*60&&!asked;n++){
      if(n===30*60){
        held=true;
        drone.poses.forEach((p,i)=>{if(p.y-drone.space.height(p.x,p.z)>.05)drone.send("D"+(i+1)+" charge");});
      }
      drone.tick(1/60);
      if(drone.scanning)drone.observe(blank,160,96);
    }
  },()=>held?1e9:.25);
  assert.ok(asked>0,"the fleet never asked who is on the ground");
});

test("the page gives createDrone the people of the scene it shows, read when the fleet asks",()=>{
  const page=readFileSync(new URL("../../scripts/world_lab.html",import.meta.url),"utf8");
  assert.match(page,/^import \{groundBodies,cityBodies\} from "\/ground_bodies\.js";$/m);
  const call=page.slice(page.indexOf("droneModule.createDrone("),page.indexOf("});",page.indexOf("droneModule.createDrone(")));
  assert.ok(call.includes("bodies:groundBodies(()=>[siteRoot?.userData.motion?.bodies,ground?cityBodies(ground):null])"),call);
});

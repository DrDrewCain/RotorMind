import test from "node:test";
import assert from "node:assert/strict";
import {readFileSync} from "node:fs";
import * as T from "../../data/robots-10/three.module.min.js";
import {createLibrary,rotorOf} from "../../scripts/model_loader.js";

const models=new URL("../../assets/models/",import.meta.url);
const fetcher=async url=>({ok:true,json:async()=>JSON.parse(readFileSync(new URL(String(url).slice("/models/".length),models)))});
const library=createLibrary(T,{fetcher});
await library.open();
const craft=library.manifest.models.filter(rotorOf);

test("every hub names a rotor in the library and stands inside its own aircraft",()=>{
  assert.ok(craft.length>=8);
  for(const entry of craft){
    const {model,hubs}=rotorOf(entry),[w,d,h]=entry.box;
    assert.ok(library.entry(model),entry.name);
    for(const hub of hubs)assert.ok(Math.abs(hub.x)<=w/2+1&&Math.abs(hub.z)<=d/2+.1&&hub.y>0&&hub.y<=h+.05&&hub.radius>0,entry.name);
  }
});

test("a complete aircraft carries one rotor on each hub in both tiers",async()=>{
  const entry=craft[0],{model,hubs}=rotorOf(entry);
  for(const tier of ["room","far"]){
    await library.load([entry.name,model],tier);
    const mesh=library.complete(entry.name,tier);
    assert.equal(mesh.children.length,hubs.length);
    mesh.children.forEach((rotor,i)=>assert.ok(Math.abs(rotor.position.x-hubs[i].x)<1e-9&&Math.abs(rotor.scale.x-hubs[i].radius)<1e-9));
  }
});

test("a model without hubs is only itself",async()=>{
  await library.load(["craft_helipad"]);
  assert.equal(library.complete("craft_helipad").children.length,0);
  assert.equal(library.complete("missing_model"),null);
});

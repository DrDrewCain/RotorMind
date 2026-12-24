import test from "node:test";
import assert from "node:assert/strict";
import * as T from "../../data/robots-10/three.module.min.js";
import {loadCitySite} from "../../scripts/city_scene.js";
import {skyUniforms} from "../../scripts/sky.js";
import {readCity} from "./city_file.mjs";

const base=readCity("kyiv"),first=base.areas[0],[bx0,bz0,bx1,bz1]=first.box;
const cx=Math.round((bx0+bx1)/2),cz=Math.round((bz0+bz1)/2);
const way=(id,c,w,[x0,z0],[x1,z1],tags={})=>({id,c,w,...tags,g:[(cx+x0)*10,(cz+z0)*10,(x1-x0)*10,(z1-z0)*10]});
const roads=[
  way("w1","primary",9.9,[0,0],[60,0],{n:"Main",o:1}),way("w2","primary",13.2,[60,0],[62,0],{n:"Main",o:1}),way("w3","primary",13.2,[62,0],[140,0],{n:"Main",o:1}),
  way("w4","residential",6.5,[100,-60],[100,60],{n:"Cross"}),way("w5","service",4,[30,0],[30,40]),
  way("w6","secondary",13.2,[0,-120],[60,-120],{n:"Two"}),way("w7","secondary",6.6,[60,-120],[120,-120],{n:"Two"}),
  way("w8","residential",5,[0,140],[60,140],{s:"gravel"}),way("w9","secondary",9.9,[120,-60],[120,60],{n:"Broad"}),
  way("w14","secondary",6.6,[90,-60],[90,60],{n:"Over",b:1,l:1}),way("w15","pedestrian",6,[0,200],[60,200],{n:"Walk"})];
const paths=[way("w10","cycleway",2.5,[0,12],[140,12]),way("w11","cycleway",3,[0,80],[140,80],{s:"gravel"}),
  way("w12","sidewalk",2,[0,16],[140,16]),way("w13","crossing",3,[60,-10],[60,20])];
const layer={...base,areas:[{...first,roads,paths,surfaces:[],rail:[]},...base.areas.slice(1)]};
const fetched=globalThis.fetch;
globalThis.fetch=async()=>({ok:true,json:async()=>layer});
const site=await loadCitySite({city:{slug:"kyiv",area:0},seed:7,label:"Kyiv"},null).finally(()=>{globalThis.fetch=fetched;});
const city=site.city,s=city.scale,mapped=JSON.stringify([city.roads,city.paths]),root=new T.Group(),release=city.build(T,root);
test.after(()=>release());

const mesh=name=>{const found=root.getObjectByName(name);assert.ok(found,name+" is drawn");return found;};
function faces(name){
  const g=mesh(name).geometry,at=(key,k)=>{const a=g.getAttribute(key);return a?Array.from({length:a.itemSize},(_,c)=>a.getComponent(k,c)):null;};
  return Array.from({length:g.getAttribute("position").count/3},(_,k)=>[0,1,2].map(i=>({at:at("position",k*3+i),colour:at("color",k*3+i),marking:at("marking",k*3+i),uv:at("uv",k*3+i)})));
}
const metres=([x,,z])=>[x/s-cx,z/s-cz];
function acrossAt(name,x,near){
  const zs=[];
  for(const face of faces(name)){
    const points=face.map(v=>metres(v.at));
    points.forEach(([ax,az],i)=>{const [bx,bz]=points[(i+1)%3];if((ax-x)*(bx-x)<0){const z=az+(bz-az)*(x-ax)/(bx-ax);if(Math.abs(z-near)<8)zs.push(z);}});
  }
  return [Math.min(...zs),Math.max(...zs)];
}
const light=([r,g,b])=>.2126*r+.7152*g+.0722*b;
const toneNear=(name,[x,z],reach)=>{
  const found=faces(name).filter(f=>f.every(v=>{const [px,pz]=metres(v.at);return Math.abs(px-x)<reach&&Math.abs(pz-z)<reach;}));
  assert.ok(found.length,name+" near "+x+","+z);
  return light(found[0][0].colour);
};
const kindsAlong=(name,z,reach=2)=>faces(name).map(f=>({kind:f[0].marking?.[0],xs:f.map(v=>metres(v.at)[0]),zs:f.map(v=>metres(v.at)[1])})).filter(f=>f.zs.every(v=>Math.abs(v-z)<reach));

test("a street that changes width between two mapped pieces widens gradually about its own centre line",()=>{
  let before=null;
  for(let x=40.1;x<85;x+=.5){
    const [low,high]=acrossAt("City streets",x,0),width=high-low;
    assert.ok(Math.abs(low+high)<.01,"centre moved to "+(low+high)/2+" at "+x);
    if(before!==null)assert.ok(Math.abs(width-before)<.35,"the edge steps "+(width-before).toFixed(2)+" m at "+x);
    before=width;
  }
  const wide=x=>{const [low,high]=acrossAt("City streets",x,0);return high-low;};
  assert.ok(Math.abs(wide(45.1)-9.9)<.01&&Math.abs(wide(80.1)-13.2)<.01);
});

test("drawing leaves the mapped widths and lines that routing uses untouched",()=>{
  assert.equal(JSON.stringify([city.roads,city.paths]),mapped);
  const widths=new Map(city.streets().edges.filter(e=>e.kind==="road").map(e=>[e.id,e.width/s]));
  for(const r of roads)assert.ok(Math.abs(widths.get(r.id)-r.w)<1e-9,r.id);
});

test("a driveway is drawn under the street in a tone nearer the pavement than the asphalt",()=>{
  const drive=toneNear("City driveways and alleys",[30,20],22),street=toneNear("City streets",[30,0],62),pavement=toneNear("City paths",[70,16],72);
  assert.ok(Math.abs(pavement-drive)<Math.abs(drive-street),[street,drive,pavement].join(" "));
  assert.ok(mesh("City driveways and alleys").material.polygonOffsetUnits>mesh("City streets").material.polygonOffsetUnits);
  assert.equal(faces("City streets").filter(f=>f.every(v=>{const [x,z]=metres(v.at);return Math.abs(x-30)<3&&z>-1&&z<41;})).length,0);
});

test("a bike lane is asphalt with edge lines that break where a street or driveway crosses it",()=>{
  const lane=kindsAlong("City bike lanes",12),solid=lane.filter(f=>f.kind===4),broken=lane.filter(f=>f.kind===5);
  const covers=(list,x)=>list.some(f=>Math.min(...f.xs)<x&&Math.max(...f.xs)>x);
  for(const x of [10,60,85,130])assert.ok(covers(solid,x)&&!covers(broken,x),"solid at "+x);
  for(const x of [30,100])assert.ok(covers(broken,x)&&!covers(solid,x),"broken at "+x);
  const [low,high]=acrossAt("City bike lanes",60,12);
  assert.ok(Math.abs(high-low-2.5)<.01&&Math.abs(high+low-24)<.01);
  assert.equal(kindsAlong("City paths",12).filter(f=>Math.max(...f.xs)-Math.min(...f.xs)>5).length,0);
  const over=(a,b)=>mesh(a).material.polygonOffsetUnits<mesh(b).material.polygonOffsetUnits;
  assert.ok(over("City paths","City bike lanes")&&over("City bike lanes","City streets"),"a crossing is painted over the lane, the lane over the street");
});

test("lane lines stop inside a junction of two marked streets and nowhere else, without cutting a dash",()=>{
  const main=faces("City streets").map(f=>({kind:f[0].marking[0],xs:f.map(v=>metres(v.at)[0]),zs:f.map(v=>metres(v.at)[1]),us:f.map(v=>v.uv[0])})).filter(f=>f.zs.every(v=>Math.abs(v)<7)&&Math.max(...f.xs)-Math.min(...f.xs)>.5);
  const kindsAt=(list,axis,at)=>[...new Set(list.filter(f=>Math.min(...f[axis])<at&&Math.max(...f[axis])>at).map(f=>f.kind))].sort();
  for(const x of [10,90,100,112,130])assert.ok(kindsAt(main,"xs",x).includes(1),"lines on Main at "+x);
  assert.ok(!kindsAt(main,"xs",120).includes(1),"no lines on Main inside Broad");
  const broad=faces("City streets").map(f=>({kind:f[0].marking[0],xs:f.map(v=>metres(v.at)[0]),zs:f.map(v=>metres(v.at)[1])})).filter(f=>f.xs.every(v=>Math.abs(v-120)<5.1)&&Math.max(...f.zs)-Math.min(...f.zs)>.5);
  assert.deepEqual([kindsAt(broad,"zs",40),kindsAt(broad,"zs",-40)],[[2],[2]]);
  assert.ok(!kindsAt(broad,"zs",3).includes(2),"no lines on Broad inside Main");
  const ends=main.filter(f=>f.kind===1).flatMap(f=>f.xs.map((x,i)=>[x,f.us[i]])).filter(([x])=>[115.05,124.95].some(edge=>Math.abs(x-edge)<.05));
  assert.ok(ends.length&&ends.every(([,u])=>Math.abs(u/12-Math.round(u/12))<1e-3),JSON.stringify(ends.slice(0,4)));
});

test("a pedestrian street is paved, not asphalt",()=>{
  const paved=kindsAlong("City driveways and alleys",200,4),tone=toneNear("City driveways and alleys",[30,200],40),street=toneNear("City streets",[30,0],62),pavement=toneNear("City paths",[70,16],72);
  assert.ok(paved.length>0);
  assert.equal(kindsAlong("City streets",200,4).length,0);
  assert.ok(Math.abs(pavement-tone)<.4*Math.abs(tone-street),[street,tone,pavement].join(" "));
});

test("a bike lane mapped as gravel stays a gravel path",()=>{
  assert.ok(kindsAlong("City paths",80).length>0);
  assert.equal(kindsAlong("City bike lanes",80).length,0);
});

test("every painted ground mesh carries a marking for each vertex",()=>{
  for(const name of ["City streets","City bike lanes","City paths"]){
    const g=mesh(name).geometry;
    assert.equal(g.getAttribute("marking")?.count,g.getAttribute("position").count,name);
  }
});

test("asphalt is lifted at night only, so it can be told from black",()=>{
  const program={vertexShader:T.ShaderLib.standard.vertexShader,fragmentShader:T.ShaderLib.standard.fragmentShader,uniforms:{}};
  mesh("City streets").material.onBeforeCompile(program);
  assert.equal(program.uniforms.skyNight,skyUniforms.skyNight);
  assert.match(program.fragmentShader,/uniform float skyNight;/);
  const [,lift]=program.fragmentShader.match(/diffuseColor\.rgb\*=1\.\+vec3\(([\d.,]+)\)\*skyNight\*step\(-\.5,cityMarking\.x\);/),[red,green,blue]=lift.split(",").map(Number);
  assert.ok(blue>1&&green>blue&&red>green,"street light warms the blue out of dark asphalt");
  const kinds=z=>new Set(kindsAlong("City streets",z,7).map(f=>f.kind)),lifted=kind=>kind>=-.5;
  assert.ok(kinds(140).size&&![...kinds(140)].some(lifted),"pale gravel is not lifted");
  assert.ok(kinds(0).size&&[...kinds(0)].every(lifted));
});

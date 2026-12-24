import test from "node:test";
import assert from "node:assert/strict";
import {existsSync} from "node:fs";
import {readFile} from "node:fs/promises";

const root=new URL("../../checkpoints/minimac-web/",import.meta.url);
const hasNet=process.env.MINIMAC_MODEL==="1"&&existsSync(new URL("manifest.json",root));

async function until(check,ms=60000){
  const start=Date.now();
  while(!check()){
    if(Date.now()-start>ms)throw Error("timed out");
    await new Promise(resolve=>setTimeout(resolve,20));
  }
}

test("the real worker loads the trunk from /brain, asks for nothing else, and warms all 101 experts when told",{skip:!hasNet},async()=>{
  const asked=[],posted=[];
  Object.assign(globalThis,{self:globalThis,postMessage:message=>posted.push(message),fetch:async url=>{
    asked.push(url);
    const name=String(url).replace(/^\/brain\//,"");
    if(!/^[a-z0-9][a-z0-9_-]*\.(json|bin|wasm)$/.test(name))return new Response(null,{status:404});
    const bytes=await readFile(new URL(name,root)).catch(()=>null);
    return bytes?new Response(bytes,{status:200,headers:{"Content-Length":String(bytes.length)}}):new Response(null,{status:404});
  }});
  await import("../../scripts/minimac_worker.js");
  await until(()=>posted.some(m=>m.type==="ready"||m.type==="error"));
  const ready=posted.find(m=>m.type==="ready");
  assert.ok(ready,JSON.stringify(posted.at(-1)));
  assert.deepEqual([ready.experts,ready.expertTotal],[0,101]);
  assert.ok(asked.every(url=>/^\/brain\/(manifest\.json|dot\.wasm|bpe\.json|vocab\.bin|layer-\d+\.bin)$/.test(url)),asked.join(" "));
  assert.equal(asked.length,20);
  globalThis.onmessage({data:{type:"warm"}});
  await until(()=>posted.some(m=>m.type==="error"||m.experts===101),120000);
  assert.equal(posted.filter(m=>m.type==="error").length,0);
  const last=posted.at(-1);
  assert.deepEqual([last.experts,last.expertTotal],[101,101]);
  assert.ok(last.bytes>1_013_000_000&&last.bytes<1_015_000_000,String(last.bytes));
  assert.equal(new Set(asked).size,asked.length,"no file is asked for twice");
});

test("the warm worker gives back ToroMind's hidden state for texts of plain facts, the same each time, and refuses more than a call may carry",{skip:!hasNet},async()=>{
  const posted=[];
  globalThis.postMessage=message=>posted.push(message);
  const reply=async(key,texts)=>{globalThis.onmessage({data:{type:"hidden",key,texts}});await until(()=>posted.some(m=>m.type==="hidden"&&m.key===key),60000);return posted.find(m=>m.type==="hidden"&&m.key===key);};
  const text="drone order: pickup 640 m, drop 1210 m, 1.6 kg, charge 78%, wind 6 m/s, head 6, across 0, -3 C, rain 0.5, due 330 s";
  const one=await reply(1,[text]);
  assert.equal(one.error,undefined,one.error);
  assert.equal(one.hidden.length,1);
  assert.equal(one.hidden[0].length,896);
  assert.ok(one.hidden[0].every(Number.isFinite));
  assert.ok(one.tokens[0]>40&&one.tokens[0]<=64,String(one.tokens[0]));
  const two=await reply(2,[text,text]);
  assert.deepEqual(Array.from(two.hidden[0]),Array.from(one.hidden[0]),"the same text gives the same hidden state, alone or beside another");
  assert.deepEqual(two.tokens,[one.tokens[0],one.tokens[0]]);
  const long=await reply(3,[Array.from({length:128},(_,i)=>String(i%10)).join(" ")]);
  assert.match(long.error,/over the 128 a call may carry/);
  assert.equal(long.refused,true);
  assert.match((await reply(4,["ok",7])).error,/texts of 1 to 256 characters/);
});

test("edge slots preserve top-one routes and embeddings on overlapping requests",{skip:!hasNet},async()=>{
  const {loadMiniMac}=await import("../../scripts/minimac_web.js");
  const reader=async name=>{
    const data=await readFile(new URL(name,root));
    return data.buffer.slice(data.byteOffset,data.byteOffset+data.byteLength);
  };
  const reference=await loadMiniMac(reader);
  const capped=await loadMiniMac(reader,undefined,{edge:true,limit:150_000_000});
  assert.ok(capped.allocated<150_000_000);
  assert.equal(await capped.warm(),false);
  const inputs=["Fly home","Find the red parcel"].map(text=>[reference.encode(text).map(reference.embed)]);
  const expected=await Promise.all(inputs.map(x=>reference.forward(x)));
  const started=performance.now();
  const actual=await Promise.all(inputs.map(x=>capped.forward(x)));
  assert.deepEqual(actual,expected);
  assert.ok(capped.experts().loaded<=7);
  assert.ok(actual.every(run=>run.routes.flat().every(route=>route.length===16)));
  console.log(JSON.stringify({defaultWasmBytes:reference.allocated,edgeWasmBytes:capped.allocated,
    peakLayerExperts:capped.experts().loaded,edgeTwoPassMs:performance.now()-started}));
});

test("the worker's name decides which package it accepts",async()=>{
  const manifest=Buffer.from(JSON.stringify({format:"another"}));
  const {digest}=await import("../../scripts/minimac_web.js");
  const own=await digest(manifest),other="0".repeat(64);
  const before={self:globalThis.self,fetch:globalThis.fetch};
  const refusal=async name=>{
    const posted=[];
    globalThis.self={name,postMessage:message=>posted.push(message)};
    globalThis.fetch=async()=>new Response(manifest,{headers:{"Content-Length":String(manifest.length)}});
    await import("../../scripts/minimac_worker.js?name="+encodeURIComponent(name));
    await until(()=>posted.some(m=>m.type==="error"),5000);
    return posted.find(m=>m.type==="error").message;
  };
  try{
    for(const mode of ["minimac","minimac-edge"]){
      assert.doesNotMatch(await refusal(mode+":"+own),/manifest mismatch/);
      assert.match(await refusal(mode+":"+other),/manifest mismatch/);
      assert.match(await refusal(mode),/manifest mismatch/);
    }
  }finally{Object.assign(globalThis,before);}
});

test("capacity follows the actual number of experts and counts router work",async()=>{
  const {capacity}=await import("../../scripts/minimac_web.js");
  const layout=[...Array(5).fill(7),...Array(11).fill(6)];
  assert.deepEqual(capacity(layout),{total:1009661184,active:190788864,experts:101});
  layout[0]++;
  assert.deepEqual(capacity(layout),{total:1019295872,active:190789760,experts:102});
  assert.throws(()=>capacity([1]),/counts/);
  for(const invalid of [0,-1,1.5,true,Number.MAX_SAFE_INTEGER]){
    assert.throws(()=>capacity([invalid,...layout.slice(1)]),/Invalid/);
  }
});

test("edge streams more than seven routes with a 1,040-expert layout and recovers from a bad shard",{skip:!hasNet},async()=>{
  const {capacity,loadMiniMac,width}=await import("../../scripts/minimac_web.js");
  const {createHash}=await import("node:crypto");
  const hash=data=>createHash("sha256").update(data).digest("hex");
  const original=name=>readFile(new URL(name,root));
  const meta=JSON.parse(await original("manifest.json"));
  // Only the layout grows in this fixture. Extra slots reuse real Q8 weights.
  const counts=meta.experts.slice(),layers=new Map(),aliases=new Map();
  meta.experts=Array(16).fill(65);
  meta.parameters=capacity(meta.experts).total;
  assert.equal(meta.parameters,10056633216);
  for(const [i,n] of counts.entries()){
    const name="layer-"+i+".bin",old=await original(name);
    const end=(2+n)*width*4,extra=Buffer.alloc((65-n)*width*4);
    extra.fill(old.subarray(2*width*4,3*width*4));
    const layer=Buffer.concat([old.subarray(0,end),extra,old.subarray(end)]);
    if(i===0){
      // An identity router with no attention residual forces the first batch
      // across a scratch-slot boundary, regardless of the trained router.
      layer.fill(0);
      for(let j=0;j<width;j++)layer.writeFloatLE(1,4*(width+j));
      for(let j=0;j<65;j++)layer.writeFloatLE(1,4*((2+j)*width+j));
    }
    layers.set(name,layer);
    meta.files[name]=hash(layer);
    for(let j=n;j<65;j++){
      const shard="expert-"+i+"-"+j+".bin",donor="expert-"+i+"-"+(j%n)+".bin";
      aliases.set(shard,donor);
      meta.files[shard]=meta.files[donor];
    }
  }
  const manifest=Buffer.from(JSON.stringify(meta)),pin=hash(manifest);
  let corrupt=true;
  const read=async name=>{
    const bytes=name==="manifest.json"?manifest:layers.get(name)??await original(aliases.get(name)??name);
    const data=bytes.buffer.slice(bytes.byteOffset,bytes.byteOffset+bytes.length);
    if(corrupt&&name==="expert-0-64.bin")new Uint8Array(data)[0]^=1;
    return data;
  };
  const limit=150_000_000;
  await assert.rejects(loadMiniMac(read),/manifest mismatch/);
  await assert.rejects(loadMiniMac(read,undefined,{pin,limit}),/no room/);
  const model=await loadMiniMac(read,undefined,{pin,edge:true,limit});
  const ids=[0,1,2,3,4,5,6,7,64];
  const batch=ids.map(id=>{const x=new Float32Array(width);x[id]=1;return [x];});
  await assert.rejects(model.forward(batch),/shard mismatch expert-0-64/);
  corrupt=false;
  const {routes,hidden}=await model.forward(batch);
  assert.deepEqual(routes.map(seq=>seq[0][0]),ids);
  assert.deepEqual(model.experts(),{total:1040,loaded:7});
  const tail=await model.forward(batch.slice(7));
  assert.deepEqual(tail.hidden,hidden.slice(7));
  assert.deepEqual(tail.routes,routes.slice(7));
  assert.ok(model.allocated<limit);
  console.log(JSON.stringify({layoutOnly:true,expertSlots:1040,wasmBytes:model.allocated,firstLayerRoutes:ids.length}));
});

import assert from "node:assert/strict";
import {createHash} from "node:crypto";
import test from "node:test";
import {createPanorama, poolViews, FACE_SIZE, WIDTH, WEIGHTS, pairedErrors, CONTROL_HEAD, PANORAMA_HEAD} from "../../scripts/panorama.js";

const hash=data=>createHash("sha256").update(data).digest("hex");
const frame=new Uint8Array(6*FACE_SIZE*FACE_SIZE*4);

test("six cube faces keep independent RGB tile averages without alpha",()=>{
  const pixels=frame.slice();
  for(let i=0;i<pixels.length;i+=4){
    pixels[i]=Math.floor(i/(FACE_SIZE*FACE_SIZE*4));
    pixels[i+1]=(i/4)%FACE_SIZE;
    pixels[i+2]=Math.floor(i/(4*FACE_SIZE))%FACE_SIZE;
    pixels[i+3]=255;
  }
  const pooled=poolViews(pixels);
  assert.equal(pooled.length,6*192);
  assert.deepEqual([...pooled.slice(0,6)],[0,4,4,0,12,4]);
  assert.deepEqual([...pooled.slice(-3)],[5,60,60]);
});

test("one weight download, no camera uploads, skips competing views",async t=>{
  const received=[],weights=new Float32Array(WEIGHTS);
  weights[weights.length-1]=.5;
  t.mock.method(globalThis,"fetch",async (url,init)=>{
    received.push([url,init.body]);
    return {ok:true,arrayBuffer:async()=>weights.buffer};
  });
  const sensor=createPanorama(async id=>id==="D1"?frame:frame.slice(1),hash(weights));
  const pending=sensor.sample("D1");
  assert.equal(await sensor.sample("D2"),null);
  const features=await pending;
  assert.equal(features.length,WIDTH);
  assert.equal(features.at(-1),Math.fround(Math.tanh(.5)));
  assert.equal(await sensor.sample("D2"),null);
  assert.equal(sensor.status().failed,1);
  assert.equal(sensor.status().skipped,1);
  assert.equal(sensor.status().frames,1);
  assert.deepEqual(received,[["/vision.bin",undefined]]);
});

test("incorrect checkpoint size, digest or nonfinite weights disable only vision",async t=>{
  let response;
  t.mock.method(globalThis,"fetch",async()=>({ok:true,arrayBuffer:async()=>response.buffer}));
  for(const weights of [new Float32Array(1),new Float32Array(WEIGHTS),new Float32Array(WEIGHTS).fill(NaN)]){
    response=weights;
    const digest=weights.length===WEIGHTS&&weights[0]===0?"f".repeat(64):hash(weights);
    const sensor=createPanorama(async()=>frame,digest);
    assert.equal(await sensor.sample("D1"),null);
    assert.equal(sensor.status().failed,1);
  }
});

test("only compare trips with both shadow estimates, including exact hits",()=>{
  const row=(v,b)=>({error:{[PANORAMA_HEAD]:v===null?null:{seconds:v},[CONTROL_HEAD]:b===null?null:{seconds:b}}});
  assert.deepEqual(pairedErrors([row(null,20)]),{paired:0,vision:null,baseline:null});
  assert.deepEqual(pairedErrors([row(0,2),row(-4,-8),row(30,null)]),{paired:2,vision:2,baseline:5});
});

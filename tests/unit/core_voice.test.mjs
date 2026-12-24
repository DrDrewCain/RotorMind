import test from "node:test";
import assert from "node:assert/strict";
import {existsSync} from "node:fs";
import {readFile} from "node:fs/promises";
import {coreVoice,loadCoreVoice,SPOKEN} from "../../scripts/core_voice.js";
import {digest,width,manifestHash} from "../../scripts/minimac_web.js";
import {plainCommand} from "../../scripts/plain_command.js";
import {loadUntrainedMiniMac} from "../../scripts/untrained_minimac.mjs";

const root=new URL("../../checkpoints/minimac-web/",import.meta.url);
const hasNet=process.env.MINIMAC_MODEL==="1"&&existsSync(new URL("manifest.json",root));
const LAYERS=[[128,128],[128,192],[192,256],[256,384]];
const TAIL=7;
const SIZE=LAYERS.reduce((sum,[ins,outs])=>sum+outs*ins*5+3*outs,0)+384*width+width+2*width+TAIL*width+SPOKEN.length*width+SPOKEN.length;

function voiceFile({manifest=manifestHash,spoken=SPOKEN,fill=i=>Math.sin(i)*.02,length=SIZE}={}){
  const text=JSON.stringify({format:"core-voice-v1",manifest,commands:spoken,threshold:.8});
  const header=new TextEncoder().encode(text.padEnd(Math.ceil(text.length/4)*4));
  const file=new Uint8Array(4+header.length+length*4);
  new DataView(file.buffer).setUint32(0,header.length,true);
  file.set(header,4);
  file.set(new Uint8Array(Float32Array.from({length},(_,i)=>fill(i)).buffer),4+header.length);
  return file.buffer;
}
const frames=Array.from({length:128},(_,t)=>Float32Array.from({length:64},(_,b)=>1+Math.sin(t*.3+b)));
const statesOf=command=>{
  const states=Array.from({length:15},()=>new Float32Array(width));
  states[14][command]=1;
  return states;
};
const readsFirstColumns=i=>{
  const start=SIZE-SPOKEN.length*width-SPOKEN.length;
  return i>=start&&i<SIZE-SPOKEN.length&&(i-start)%width===Math.floor((i-start)/width)?9:0;
};

test("a sound becomes eight tokens followed by the seven the core was taught with",()=>{
  const voice=coreVoice(voiceFile());
  const tokens=voice.tokens(frames);
  assert.equal(tokens.length,15);
  assert.ok(tokens.every(token=>token.length===width&&token.every(Number.isFinite)));
  assert.deepEqual(voice.tokens(frames.map(row=>row.map(v=>v*7)))[0].map(v=>Math.fround(v*100)|0),tokens[0].map(v=>Math.fround(v*100)|0),"loudness changes nothing");
});

test("the core's last state decides the command, and an unsure or silent answer is no command",()=>{
  const voice=coreVoice(voiceFile({fill:readsFirstColumns}));
  assert.deepEqual([voice.command(statesOf(3)).command,voice.command(statesOf(0)).command],["Fly home",null]);
  const unsure=statesOf(3);
  unsure[14][4]=1;
  assert.equal(voice.command(unsure).command,null);
  assert.throws(()=>voice.command(statesOf(3).slice(1)),/states/);
});

test("weights made for another core, another command list or another shape are refused",()=>{
  assert.throws(()=>coreVoice(voiceFile({manifest:"0".repeat(64)})),/does not match/);
  assert.throws(()=>coreVoice(voiceFile({spoken:[...SPOKEN].reverse()})),/does not match/);
  assert.throws(()=>coreVoice(voiceFile({length:SIZE-1})),/weights/);
  assert.throws(()=>coreVoice(voiceFile({fill:i=>i===5?NaN:0})),/weights/);
});

test("each token carries only its own numbers to the worker",()=>{
  assert.ok(coreVoice(voiceFile()).tokens(frames).every(token=>token.buffer.byteLength===width*4));
});

test("a recording may be wiped as soon as it is handed over, and a changed voice file is refused",async t=>{
  const file=voiceFile(),wave=Float32Array.from({length:16000},(_,i)=>.4*Math.sin(i*.2)),asked=[];
  t.mock.method(globalThis,"fetch",async()=>new Response(file));
  const core={status:()=>({state:"ready"}),whole:async sequences=>{asked.push(sequences[0]);return [statesOf(3)];}};
  const hear=await loadCoreVoice(core,await digest(file)),first=hear(wave.slice()),wiped=wave.slice(),second=hear(wiped);
  wiped.fill(0);
  await Promise.all([first,second]);
  assert.equal(asked.length,2);
  assert.deepEqual(asked[1],asked[0]);
  assert.equal(await hear(new Float32Array(16000)),null);
  await assert.rejects(loadCoreVoice(core,"0".repeat(64)),/digest/);
});

test("every spoken command is one the simulator understands when typed",()=>{
  assert.equal(SPOKEN.length,15);
  assert.deepEqual(SPOKEN.slice(11).map(text=>plainCommand(text)?.kind),["parcel","deliver","ask","ask"]);
});

test("read as a whole, an early token sees the later ones, and a token alone reads the same either way",{skip:!hasNet},async()=>{
  const read=async name=>{
    const bytes=await readFile(new URL(name,root));
    return bytes.buffer.slice(bytes.byteOffset,bytes.byteOffset+bytes.byteLength);
  };
  const net=await loadUntrainedMiniMac(read,1);
  const row=[5,6,7].map(id=>net.embed(id)),other=[5,6,9].map(id=>net.embed(id));
  const ordered=await net.forward([row]),whole=await net.forward([row],{whole:true}),changed=await net.forward([other],{whole:true});
  assert.equal(ordered.states,undefined);
  assert.equal(whole.states[0].length,3);
  assert.notDeepEqual(whole.states[0][0],changed.states[0][0]);
  const [alone,aloneWhole]=[await net.forward([row.slice(0,1)]),await net.forward([row.slice(0,1)],{whole:true})];
  assert.deepEqual(alone.hidden[0],aloneWhole.states[0][0]);
});

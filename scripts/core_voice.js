// @ts-check
import {acousticFrames} from "./audio_encoder.js";
import {INTENTS} from "./audio_intents.js";
import {digest,manifestHash,width} from "./minimac_web.js";

/** @typedef {Float32Array} Vector */
/** @typedef {{command:string|null,probability:number}} Heard */
/** @typedef {{status:()=>{state:string},whole:(sequences:Vector[][])=>Promise<Vector[][]|null>}} WholeCore */

export const SPOKEN=Object.freeze([...INTENTS,"Go to the parcel","Deliver it","Why did you do that","What are you doing"]);
const FORMAT="core-voice-v1",BANDS=64,FRAMES=128,GROUPS=8,SOUNDS=8,TAIL=7,KERNEL=5,SMALL=1e-5;
const LAYERS=Object.freeze([[2*BANDS,128],[128,192],[192,256],[256,384]]);
const LAST=384;

/** @param {number} x */
function errorFunction(x){
  const z=Math.abs(x),t=1/(1+.5*z);
  const series=[1.00002368,.37409196,.09678418,-.18628806,.27886807,-1.13520398,1.48851587,-.82215223,.17087277];
  const sum=series.reduceRight((total,c)=>total*t+c,0);
  const tail=t*Math.exp(-z*z-1.26551223+t*sum);
  return x>=0?1-tail:tail-1;
}
/** @param {number} x */
const gelu=x=>.5*x*(1+errorFunction(x/Math.SQRT2));

/** @param {ArrayBuffer} binary */
function headerOf(binary){
  const size=new DataView(binary).getUint32(0,true);
  if(size>4096||size%4||binary.byteLength<4+size)throw Error("Invalid voice header");
  return {meta:JSON.parse(new TextDecoder().decode(new Uint8Array(binary,4,size))),data:new Float32Array(binary,4+size)};
}

/** @param {Vector[]} frames */
function levelsOf(frames){
  const peak=Math.max(1e-10,...frames.map(row=>Math.max(...row)));
  const levels=frames.map(row=>row.map(v=>Math.min(1,Math.max(0,1+Math.log10(Math.max(1e-6,v/peak))/6))));
  const mean=levels[0].map((_,band)=>levels.reduce((sum,row)=>sum+row[band],0)/levels.length);
  return levels.map(row=>Float32Array.of(...row.map(v=>2*v),...row.map((v,band)=>2*(v-mean[band]))));
}

/** @param {Vector[]} frames @param {Vector} gain @param {Vector} shift */
function groupNorm(frames,gain,shift){
  const channels=gain.length/GROUPS;
  const out=frames.map(row=>new Float32Array(row.length));
  for(let start=0;start<gain.length;start+=channels){
    let sum=0,squares=0;
    for(const row of frames)for(let c=start;c<start+channels;c++){sum+=row[c];squares+=row[c]*row[c];}
    const count=frames.length*channels,mean=sum/count,spread=Math.sqrt(Math.max(0,squares/count-mean*mean)+SMALL);
    for(const [t,row] of frames.entries())for(let c=start;c<start+channels;c++)out[t][c]=(row[c]-mean)/spread*gain[c]+shift[c];
  }
  return out;
}

/** @param {Vector} row @param {Vector} gain @param {Vector} shift */
function layerNorm(row,gain,shift){
  const mean=row.reduce((sum,v)=>sum+v,0)/row.length;
  const spread=Math.sqrt(row.reduce((sum,v)=>sum+(v-mean)**2,0)/row.length+SMALL);
  return row.map((v,i)=>(v-mean)/spread*gain[i]+shift[i]);
}

/** @param {Vector} weight @param {Vector} bias */
function strided(weight,bias){
  const outs=bias.length,ins=weight.length/outs/KERNEL;
  /** @param {Vector[]} frames */
  return frames=>Array.from({length:frames.length/2},(_,t)=>{
    const out=bias.slice();
    for(let j=0;j<KERNEL;j++){
      const row=frames[2*t+j-2];
      if(!row)continue;
      for(let k=0;k<outs;k++){
        let sum=0;
        for(let i=0;i<ins;i++)sum+=row[i]*weight[(k*ins+i)*KERNEL+j];
        out[k]+=sum;
      }
    }
    return out;
  });
}

/** @param {Vector} weight @param {Vector} bias @param {Vector} x */
function linear(weight,bias,x){
  return bias.map((b,k)=>{
    let sum=b;
    for(let i=0;i<x.length;i++)sum+=weight[k*x.length+i]*x[i];
    return sum;
  });
}

/** @param {ArrayBuffer} binary */
export function coreVoice(binary){
  const {meta,data}=headerOf(binary);
  if(meta.format!==FORMAT||meta.manifest!==manifestHash||JSON.stringify(meta.commands)!==JSON.stringify(SPOKEN)
      ||!(meta.threshold>0&&meta.threshold<1))throw Error("This voice does not match ToroMind");
  const threshold=meta.threshold;
  let cursor=0;
  /** @param {number} count */
  const take=count=>data.subarray(cursor,cursor+=count);
  const layers=LAYERS.map(([ins,outs])=>({step:strided(take(outs*ins*KERNEL),take(outs)),gain:take(outs),shift:take(outs)}));
  const outWeight=take(LAST*width),outBias=take(width),gain=take(width),shift=take(width);
  const tail=Array.from({length:TAIL},()=>take(width).slice());
  const readWeight=take(SPOKEN.length*width),readBias=take(SPOKEN.length);
  if(cursor!==data.length||!data.every(Number.isFinite))throw Error("Invalid voice weights");

  /** @param {Vector[]} frames */
  function tokens(frames){
    if(frames.length!==FRAMES||frames.some(row=>row.length!==BANDS))throw Error("Invalid sound frames");
    const sounds=layers.reduce((rows,layer)=>groupNorm(layer.step(rows),layer.gain,layer.shift).map(row=>row.map(gelu)),levelsOf(frames));
    return [...sounds.map(row=>layerNorm(linear(outWeight,outBias,row),gain,shift)),...tail];
  }
  /** @param {Vector[]} states @returns {Heard} */
  function command(states){
    if(states.length!==SOUNDS+TAIL||states.some(row=>row.length!==width))throw Error("Unexpected core states");
    const pooled=states[states.length-1].map((v,i)=>v+states.slice(0,SOUNDS).reduce((sum,row)=>sum+row[i],0)/SOUNDS);
    const scores=linear(readWeight,readBias,pooled),best=Math.max(...scores),id=scores.indexOf(best);
    const probability=1/scores.reduce((sum,v)=>sum+Math.exp(v-best),0);
    return {command:id>0&&probability>=threshold?SPOKEN[id]:null,probability};
  }
  return {tokens,command};
}

/** @param {WholeCore} core @param {string} sha */
export async function loadCoreVoice(core,sha){
  const response=await fetch("/voice.bin",{cache:"no-store"});
  if(!response.ok)throw Error("Cannot read the voice weights");
  const binary=await response.arrayBuffer();
  if(await digest(binary)!==sha)throw Error("Voice digest mismatch");
  const voice=coreVoice(binary);
  /** @param {Vector} wave @returns {Promise<Heard|null>} */
  return async wave=>{
    const frames=acousticFrames(wave);
    if(!frames)return null;
    const states=await core.whole([voice.tokens(frames)]);
    if(!states)throw Error("ToroMind did not answer");
    return voice.command(states[0]);
  };
}

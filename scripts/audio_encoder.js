// @ts-check
// Browser inference for src/speech/command_encoder.py. No audio leaves the device.
import {digest,manifestHash,width} from "./minimac_web.js";
import {INTENTS} from "./audio_intents.js";
const BANDS=64,N=256,FRAMES=128,HOP=N/2;
const hann=Float64Array.from({length:N},(_,i)=>.5-.5*Math.cos(2*Math.PI*i/N));
const cosine=hann.map((_,i)=>Math.cos(2*Math.PI*i/N)),sine=hann.map((_,i)=>-Math.sin(2*Math.PI*i/N));
const reversed=Uint8Array.from(hann,(_,i)=>parseInt(i.toString(2).padStart(8,"0").split("").reverse().join(""),2));

/** @param {Float32Array} wave @param {number} start */
function spectrum(wave,start){
  const re=hann.map((_,j)=>wave[start+reversed[j]]*hann[reversed[j]]),im=new Float64Array(N);
  for(let len=2;len<=N;len*=2){
    for(let i=0;i<N;i+=len)for(let k=0;k<len/2;k++){
      const a=i+k,b=a+len/2,t=k*N/len;
      const r=re[b]*cosine[t]-im[b]*sine[t],s=re[b]*sine[t]+im[b]*cosine[t];
      re[b]=re[a]-r;im[b]=im[a]-s;re[a]+=r;im[a]+=s;
    }
  }
  const bins=new Float32Array(BANDS);
  for(let k=0;k<N/2;k++)bins[k>>1]+=re[k]*re[k]+im[k]*im[k];
  return bins;
}

/** @param {Float32Array} wave 16 kHz mono */
export function acousticFrames(wave){
  if(wave.length<3200||wave.length>80000||!wave.every(x=>Number.isFinite(x)&&Math.abs(x)<=1))return null;
  const power=Array.from({length:1+Math.floor((wave.length-N)/HOP)},(_,i)=>spectrum(wave,i*HOP));
  const level=power.map(row=>row.reduce((a,b)=>a+b,0)),peak=Math.max(...level);
  if(peak<.05)return null;
  const start=Math.max(0,level.findIndex(v=>v>=.02*peak)-7);
  const end=Math.min(level.length-1,level.findLastIndex(v=>v>=.02*peak)+7);
  return Array.from({length:FRAMES},(_,i)=>power[start+Math.round((end-start)*i/(FRAMES-1))]);
}

/** @param {Float32Array} x */
function unit(x){
  const norm=Math.hypot(...x);
  if(!Number.isFinite(norm)||norm<1e-10)throw Error("Invalid audio representation");
  return x.map(v=>v/norm);
}

/** @param {ArrayBuffer} binary @param {Float32Array[]} states */
export function audioInput(binary,states){
  const size=new DataView(binary).getUint32(0,true);
  if(size>4096||size%4||binary.byteLength>2_000_000)throw Error("Invalid audio header");
  const meta=JSON.parse(new TextDecoder().decode(new Uint8Array(binary,4,size)));
  if(meta.format!==1||meta.manifest!==manifestHash||JSON.stringify(meta.intents)!==JSON.stringify(INTENTS)
      ||meta.temperature!==20||meta.threshold!==.8)throw Error("Audio input does not match ToroMind");
  if(states.length!==INTENTS.length||states.some(s=>s.length!==width))throw Error("Missing command states");
  const mean=states[0].map((_,j)=>states.reduce((sum,row)=>sum+row[j],0)/states.length);
  const keys=states.map(row=>unit(row.map((v,j)=>v-mean[j])));
  const data=new Float32Array(binary,4+size);
  let cursor=0;
  /** @param {number} n */
  function take(n){cursor+=n;return data.subarray(cursor-n,cursor);}
  /** @param {number} ins @param {number} outs */
  function linear(ins,outs){
    const w=take(ins*outs),bias=take(outs);
    /** @param {Float32Array} x */
    return x=>bias.map((b,k)=>{
      let sum=b;
      for(let i=0;i<ins;i++)sum+=w[k*ins+i]*x[i];
      return sum;
    });
  }
  const mask1=linear(128,80),mask2=linear(80,64);
  /** @param {number} ins @param {number} outs */
  function convolution(ins,outs){
    const w=take(outs*ins*5),bias=take(outs);
    /** @param {Float32Array[]} frames */
    return frames=>Array.from({length:frames.length/2},(_,t)=>bias.map((b,k)=>{
      let sum=b;
      for(let j=0;j<5;j++){
        const x=frames[2*t+j-2];
        if(!x)continue;
        for(let i=0;i<ins;i++)sum+=x[i]*w[(k*ins+i)*5+j];
      }
      return Math.max(0,sum);
    }));
  }
  const layers=[convolution(64,64),convolution(64,80),convolution(80,96),convolution(96,96)];
  const project=linear(192,width);
  if(cursor!==data.length||!data.every(Number.isFinite))throw Error("Invalid audio weights");
  /** @param {Float32Array} wave */
  return wave=>{
    const frames=acousticFrames(wave);
    if(!frames)return null;
    const peak=Math.max(...frames.map(row=>Math.max(...row)));
    const levels=frames.map(row=>row.map(v=>1+Math.log10(Math.max(1e-6,v/peak))/6));
    const avg=levels[0].map((_,j)=>levels.reduce((sum,row)=>sum+row[j],0)/FRAMES);
    const masked=levels.map(row=>{
      const features=Float32Array.of(...row,...row.map((v,j)=>v-avg[j]));
      const gains=mask2(mask1(features).map(v=>Math.max(0,v)));
      return row.map((v,j)=>v/(1+Math.exp(-gains[j])));
    });
    const encoded=layers.reduce((x,layer)=>layer(x),masked);
    const pooled=Float32Array.of(...encoded[0].map((_,i)=>encoded.reduce((a,r)=>a+r[i],0)/encoded.length),
      ...encoded[0].map((_,i)=>Math.max(...encoded.map(r=>r[i]))));
    const latent=unit(project(pooled));
    const scores=keys.map(row=>meta.temperature*row.reduce((a,v,j)=>a+v*latent[j],0));
    const best=Math.max(...scores),id=scores.indexOf(best);
    const probability=1/scores.reduce((a,v)=>a+Math.exp(v-best),0);
    return {command:id>0&&probability>=meta.threshold?INTENTS[id]:null,probability,latent};
  };
}

/** @param {string} sha @param {Float32Array[]} states */
export async function loadAudioInput(sha,states){
  const response=await fetch("/audio.bin",{cache:"no-store"});
  if(!response.ok)throw Error("Cannot read audio input");
  const binary=await response.arrayBuffer();
  if(await digest(binary)!==sha)throw Error("Audio digest mismatch");
  return audioInput(binary,states);
}

// @ts-check
export const PANORAMA_HEAD="hidden B + vision";
export const CONTROL_HEAD="hidden B on camera trips";
export const PANORAMA_VERSION="minimac-cube-v1";
export const FACE_SIZE=64;
export const WIDTH=6*16;
const INPUT=8*8*3,HIDDEN=48,LATENT=16;
export const WEIGHTS=(INPUT+1)*HIDDEN+(HIDDEN+1)*LATENT;

// Perspective tiles near a cube corner cover less of the sphere.
const area=Float32Array.from({length:INPUT},(_,i)=>{
  const tile=Math.floor(i/3),u=(tile%8-3.5)/4,v=(Math.floor(tile/8)-3.5)/4;
  return (1+u*u+v*v)**(-1.5);
});

/** Average 8 by 8 pixel tiles, preserving face and WebGL row order.
 * @param {Uint8Array} pixels */
export function poolViews(pixels){
  if(pixels.length!==6*FACE_SIZE*FACE_SIZE*4)throw Error("Incomplete camera frame");
  const tiles=new Uint8Array(6*INPUT);
  for(let y=0;y<6*FACE_SIZE;y+=8)for(let x=0;x<FACE_SIZE;x+=8){
    let r=0,g=0,b=0;
    for(let row=y;row<y+8;row++)for(let col=x;col<x+8;col++){
      const i=(row*FACE_SIZE+col)*4;
      r+=pixels[i];g+=pixels[i+1];b+=pixels[i+2];
    }
    const j=(y+x/8)*3;
    tiles[j]=Math.round(r/64);tiles[j+1]=Math.round(g/64);tiles[j+2]=Math.round(b/64);
  }
  return tiles;
}

/** @param {Uint8Array} tiles @param {Float32Array} weights */
export function encodeViews(tiles,weights){
  if(tiles.length!==6*INPUT||weights.length!==WEIGHTS)throw Error("Incorrect encoder dimensions");
  const output=new Float32Array(WIDTH);
  const hidden=new Float32Array(HIDDEN);
  const bias=INPUT*HIDDEN,second=bias+HIDDEN,final=second+LATENT*HIDDEN;
  for(let face=0;face<6;face++){
    for(let i=0;i<HIDDEN;i++){
      let sum=weights[bias+i];
      for(let j=0;j<INPUT;j++)sum+=weights[i*INPUT+j]*area[j]*(tiles[face*INPUT+j]/127.5-1);
      hidden[i]=Math.tanh(sum);
    }
    for(let i=0;i<LATENT;i++){
      let sum=weights[final+i];
      for(let j=0;j<HIDDEN;j++)sum+=weights[second+i*HIDDEN+j]*hidden[j];
      output[face*LATENT+i]=Math.tanh(sum);
    }
  }
  if(!output.every(Number.isFinite))throw Error("Invalid visual features");
  return output;
}

/** @param {string} digest */
async function readEncoder(digest){
  const res=await fetch("/vision.bin",{signal:AbortSignal.timeout(10000)});
  if(!res.ok)throw Error("No visual model");
  const data=await res.arrayBuffer();
  if(data.byteLength!==WEIGHTS*4)throw Error("Wrong checkpoint size");
  const actual=new Uint8Array(await crypto.subtle.digest("SHA-256",data));
  if(Array.from(actual,x=>x.toString(16).padStart(2,"0")).join("")!==digest)throw Error("Visual model changed");
  const weights=new Float32Array(data);
  if(!weights.every(Number.isFinite))throw Error("Invalid vision weights");
  return weights;
}

/** @typedef {import("./live_learner.js").Scored} Scored */
/** @param {(machine:string)=>Promise<Uint8Array>} capture @param {string} digest */
export function createPanorama(capture,digest){
  const ready=readEncoder(digest).catch(()=>null);
  let busy=false;
  const stats={frames:0,skipped:0,failed:0,lastMs:0};
  /** @param {string} machine */
  async function sample(machine){
    if(busy){stats.skipped++;return null;}
    busy=true;
    const began=performance.now();
    try{
      const view=capture(machine);
      const [weights,pixels]=await Promise.all([ready,view]);
      if(!weights)throw Error("Visual model unavailable");
      const features=encodeViews(poolViews(pixels),weights);
      stats.frames++;
      stats.lastMs=Math.round(performance.now()-began);
      return features;
    }catch{stats.failed++;return null;}
    finally{busy=false;}
  }
  return {sample,status:()=>({...stats,busy,digest})};
}

/** @param {Scored[]} recent */
export function pairedErrors(recent){
  let paired=0,vision=0,baseline=0;
  for(const {error} of recent){
    const a=error[PANORAMA_HEAD],b=error[CONTROL_HEAD];
    if(!a||!b)continue;
    paired++;
    vision+=Math.abs(a.seconds);
    baseline+=Math.abs(b.seconds);
  }
  return {paired,vision:paired?vision/paired:null,baseline:paired?baseline/paired:null};
}

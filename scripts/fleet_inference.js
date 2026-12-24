// @ts-check
/** @typedef {import("./machine_model.js").ModelStatus} ModelStatus */
/** @typedef {{latents:Float32Array[],outcomes:Float32Array[],routes:number[][][],ms:number}} Prediction */
/** @typedef {{features:string[],outcomes:string[],latent:number}} WorldShape */
/** @typedef {{hidden:Float32Array[],tokens:number[],forwardMs:number}} Hidden */
/** @typedef {{refused:string}} Refused */
/** @typedef {{states:Float32Array[][]}} Whole */
/** @typedef {Hidden|Whole|Refused|null} Reply */
/** @typedef {{finish:(reply:Reply)=>void,handle:unknown}} Pass */
import {statusOf} from "./machine_model.js";
import {createLooks} from "./look_loop.js";

export const PASS_DEADLINE_MS=30000;
/** @type {Readonly<Record<ModelStatus["state"],string>>} */
const WAITING=Object.freeze({ready:"",loading:"the model is loading",restarting:"the model is starting again",failed:"the model did not load",off:"the model is off"});
export const RESTART_PAUSES_MS=Object.freeze([0,10000,20000,40000,80000,160000,300000]);

/** @param {unknown} value @returns {value is Float32Array[]} */
const isVectors=value=>Array.isArray(value)&&value.length>0&&value.every(v=>v instanceof Float32Array&&v.length>0);
/** @param {unknown} value @returns {value is Float32Array[][]} */
const isStates=value=>Array.isArray(value)&&value.length>0&&value.every(isVectors);

/**
 * @param {{worker?:()=>Worker,edge?:boolean,clock?:()=>number,timer?:(fn:()=>void,ms:number)=>unknown,cancel?:(handle:unknown)=>void,deadline?:number,inFlight?:number,warmAfter?:number,
 *   passDeadline?:number,pauses?:readonly number[],hidden?:()=>boolean,stall?:number,onChange?:(status:ModelStatus)=>void}} [options]
 */
export function startModel({edge=false,worker=()=>new Worker("/minimac_worker.js",{type:"module",name:edge?"minimac-edge":""}),clock=()=>performance.now(),
  timer=(fn,ms)=>setTimeout(fn,ms),cancel=handle=>clearTimeout(/** @type {number} */(handle)),deadline=10000,inFlight=2,warmAfter=2000,
  passDeadline=PASS_DEADLINE_MS,pauses=RESTART_PAUSES_MS,hidden=()=>false,stall,onChange=()=>{}}={}){
  let started=clock();
  const status=statusOf("loading");
  if(edge)status.edge=true;
  /** @type {WorldShape|null} */
  let world=null;
  /** @type {Worker|null} */
  let service=null;
  let next=0,tries=0;
  /** @type {Map<number,(reply:Prediction|null)=>void>} */
  const pending=new Map();
  /** @type {Map<number,Pass>} */
  const passes=new Map();
  /** @type {Set<number>} */
  const asked=new Set();
  let shown=JSON.stringify(status);
  function changed(){
    const now=JSON.stringify(status);
    if(now===shown)return;
    shown=now;
    try{onChange({...status});}catch{}
  }
  const looks=createLooks({
    post:rows=>{
      if(!service||status.state!=="ready")return null;
      const key=++next;
      service.postMessage({type:"predict",key,rows});
      return key;
    },
    shape:()=>world,waiting:()=>WAITING[status.state],stall,onChange:()=>{try{onChange({...status});}catch{}}
  });
  function stop(){
    service?.terminate();service=null;world=null;
    asked.clear();looks.reset();
    for(const finish of [...pending.values()])finish(null);
    for(const pass of [...passes.values()])pass.finish(null);
  }
  /** @param {string} reason */
  function fail(reason){
    if(status.state==="failed")return;
    status.state="failed";status.reason=reason;status.retryMs=null;
    stop();
    changed();
  }
  /** @param {string} reason */
  function restart(reason){
    if(status.state==="failed"||status.state==="restarting")return;
    stop();
    const pause=pauses[Math.min(tries,pauses.length-1)]??0;
    tries++;
    Object.assign(status,{state:"restarting",reason,restarts:status.restarts+1,retryMs:pause});
    changed();
    timer(launch,pause);
  }
  /** @param {number} key @param {Pass["finish"]} finish */
  function arm(key,finish){
    return timer(()=>{
      const pass=passes.get(key);
      if(!pass)return;
      if(hidden()){pass.handle=arm(key,finish);return;}
      finish(null);
      restart("a pass took longer than "+Math.round(passDeadline/1000)+" s");
    },passDeadline);
  }
  function launch(){
    if(status.state==="failed")return;
    started=clock();
    Object.assign(status,{state:"loading",bytes:0,readyMs:null,experts:0,expertTotal:0,retryMs:null});
    try{
      const made=worker();
      service=made;
      made.onerror=()=>{if(service===made)restart("the model worker stopped");};
      made.onmessage=({data})=>{
        if(service!==made||status.state==="failed")return;
        if(Number.isFinite(data?.bytes))status.bytes=data.bytes;
        if(Number.isInteger(data?.experts)&&Number.isInteger(data?.expertTotal)){status.experts=data.experts;status.expertTotal=data.expertTotal;}
        if(data?.type==="ready"&&status.state==="loading"){
          status.state="ready";status.readyMs=clock()-started;world=data.world??null;
          timer(()=>{if(service===made)made.postMessage({type:"warm"});},warmAfter);
        }
        if(data?.type==="error"){
          const message=typeof data.message==="string"?data.message:"the package was refused";
          if(data.passing===true)restart(message);else fail(message);
        }
        if(data?.type==="predicted"&&!asked.delete(data.key))looks.answer(data);
        else if(data?.type==="predicted")pending.get(data.key)?.(Array.isArray(data.outcomes)?{latents:data.latents,outcomes:data.outcomes,routes:data.routes,ms:data.ms}:null);
        if(data?.type==="hidden"||data?.type==="whole")answered(data);
        changed();
      };
    }catch{fail("this browser cannot start the model worker");}
    changed();
  }
  /** @param {Record<string,unknown>} data */
  function answered(data){
    const pass=typeof data.key==="number"?passes.get(data.key):undefined;
    if(!pass)return;
    if(isVectors(data.hidden)&&Array.isArray(data.tokens)&&typeof data.forwardMs==="number"){
      tries=0;
      pass.finish({hidden:data.hidden,tokens:data.tokens.filter(n=>typeof n==="number"),forwardMs:data.forwardMs});
      return;
    }
    if(data.type==="whole"&&isStates(data.states)){
      tries=0;
      pass.finish({states:data.states});
      return;
    }
    if(data.refused===true){pass.finish({refused:typeof data.error==="string"?data.error:"the worker refused the texts"});return;}
    pass.finish(null);
    restart(typeof data.error==="string"?"a pass failed: "+data.error:"a pass came back empty");
  }
  launch();
  /** @param {number[][]} rows @returns {Promise<Prediction|null>} */
  function predict(rows){
    const target=service;
    if(!target||status.state!=="ready"||!world||pending.size>=inFlight)return Promise.resolve(null);
    const key=++next;
    asked.add(key);
    return new Promise(resolve=>{
      /** @param {Prediction|null} reply */
      const finish=reply=>{if(!pending.has(key))return;pending.delete(key);cancel(handle);resolve(reply);};
      const handle=timer(()=>finish(null),deadline);
      pending.set(key,finish);
      target.postMessage({type:"predict",key,rows});
    });
  }
  /** @param {Record<string,unknown>} message @returns {Promise<Reply>} */
  function pass(message){
    const target=service;
    if(!target||status.state!=="ready")return Promise.resolve(null);
    const key=++next;
    return new Promise(resolve=>{
      /** @param {Reply} reply */
      const finish=reply=>{const known=passes.get(key);if(!known)return;passes.delete(key);cancel(known.handle);resolve(reply);};
      passes.set(key,{finish,handle:arm(key,finish)});
      target.postMessage({...message,key});
    });
  }
  /** @param {string[]} texts @returns {Promise<Hidden|Refused|null>} */
  async function hiddenOf(texts){
    const reply=await pass({type:"hidden",texts});
    return reply&&"states" in reply?null:reply;
  }
  /** @param {Float32Array[][]} sequences @returns {Promise<Float32Array[][]|null>} */
  async function whole(sequences){
    const reply=await pass({type:"whole",sequences});
    return reply&&"states" in reply?reply.states:null;
  }
  function wake(){
    for(const [key,known] of passes){cancel(known.handle);known.handle=arm(key,known.finish);}
  }
  return {status:()=>({...status}),world:()=>world,predict,hidden:hiddenOf,whole,wake,busy:()=>passes.size,look:looks.look,looks:looks.status,latest:looks.latest,restartLooks:looks.reset};
}

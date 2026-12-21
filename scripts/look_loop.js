// @ts-check
import {forWorker,workerFields} from "./fleet_sense.js";

export const LOOK_STALL=10;

/** @typedef {import("./fleet_sense.js").Sensed} Sensed */
/** @typedef {{features:string[],outcomes:string[]}} WorldShape */
/** @typedef {{state:"off"|"refused"|"running"|"stopped",reason:string,machines:string[],sent:number,onTime:number,late:number,wrong:number,skipped:number,planner:number,restarts:number}} LookStatus */
/** @typedef {{second:number,machines:string[],outcomes:number[][]}} Taken */
/** @typedef {{key:number,second:number,machines:string[],late:boolean,answer:number[][]|null}} Look */

/** @param {string} reason @param {string[]} [machines] @returns {LookStatus} */
const looksOff=(reason,machines=[])=>({state:"off",reason,machines,sent:0,onTime:0,late:0,wrong:0,skipped:0,planner:0,restarts:0});

/** @param {unknown} value @returns {value is string[]} */
const names=value=>Array.isArray(value)&&value.length>0&&value.every(name=>typeof name==="string"&&name.length>0);

/** @param {unknown} world @returns {{world:WorldShape}|{state:"off"|"refused",reason:string}} */
function lookShape(world){
  if(world===null||world===undefined)return {state:"off",reason:"no trained package"};
  if(typeof world!=="object"||!("features" in world)||!("outcomes" in world)||!names(world.features)||!names(world.outcomes))return {state:"refused",reason:"the trained package was refused"};
  if(world.features.length!==workerFields.length||world.features.some((name,k)=>name!==workerFields[k]))return {state:"refused",reason:"the trained package reads other fields than the page senses"};
  return {world:{features:world.features,outcomes:world.outcomes}};
}

/** @param {unknown} value @param {number} width @returns {value is ArrayLike<number>} */
function outcomeRow(value,width){
  if(!Array.isArray(value)&&!(value instanceof Float32Array))return false;
  return value.length===width&&Array.from(value).every(Number.isFinite);
}

/** @param {unknown} value @param {number} count @param {number} width @returns {number[][]|null} */
function outcomesOf(value,count,width){
  if(!Array.isArray(value)||value.length!==count)return null;
  const rows=[];
  for(const row of value){
    if(!outcomeRow(row,width))return null;
    rows.push(Array.from(row));
  }
  return rows;
}

/** @param {{post:(rows:number[][])=>number|null,shape:()=>unknown,waiting:()=>string,stall?:number,onChange?:(status:LookStatus)=>void}} options */
export function createLooks({post,shape,waiting,stall=LOOK_STALL,onChange=()=>{}}){
  let status=looksOff("");
  /** @type {Look|null} */
  let flight=null;
  /** @type {Taken|null} */
  let latest=null;
  let silent=0,lastKey=0,retired=0;
  let heard=status.state+status.reason;
  function told(){
    const now=status.state+status.reason;
    if(now===heard)return;
    heard=now;
    try{onChange({...status});}catch{}
  }
  /** @param {string} reason */
  function stop(reason){
    status.state="stopped";status.reason=reason;flight=null;
  }
  function settle(){
    if(flight?.answer){
      status.onTime++;
      latest={second:flight.second,machines:flight.machines,outcomes:flight.answer};
      flight=null;silent=0;
      return;
    }
    if(status.sent>0)status.planner++;
    if(!flight)return;
    if(!flight.late){flight.late=true;status.late++;}
    silent++;
    if(silent<stall)return;
    const quiet="no answer from the model for "+stall+" fleet seconds";
    if(status.restarts>0){stop(quiet+", after starting again once");return;}
    status.restarts++;status.reason="started again after "+quiet;
    retired=flight.key;flight=null;silent=0;
  }
  /** @param {number} second @param {Sensed[]|null} sensed */
  function look(second,sensed){
    if(status.state==="stopped")return;
    const machines=sensed?sensed.map(s=>s.id):status.machines;
    const pending=waiting();
    if(pending){
      status=looksOff(pending,machines);flight=null;
      told();
      return;
    }
    const checked=lookShape(shape());
    if("reason" in checked){
      status={...looksOff(checked.reason,machines),state:checked.state};flight=null;
      told();
      return;
    }
    if(status.state!=="running")status={...looksOff("",machines),state:"running"};
    status.machines=machines;
    settle();
    if(status.state==="running"&&sensed?.length){
      if(flight)status.skipped++;
      else{
        const key=post(sensed.map(s=>forWorker(s.row)));
        if(key!==null){
          lastKey=key;
          flight={key,second,machines,late:false,answer:null};
          status.sent++;
        }
      }
    }
    told();
  }
  /** @param {{key?:unknown,outcomes?:unknown}} reply */
  function answer(reply){
    if(status.state!=="running")return;
    const key=reply.key;
    if(typeof key==="number"&&key<=retired&&key!==flight?.key)return;
    if(!flight||key!==flight.key||flight.answer){status.wrong++;return;}
    const checked=lookShape(shape());
    const outcomes="world" in checked?outcomesOf(reply.outcomes,flight.machines.length,checked.world.outcomes.length):null;
    silent=0;
    if(!outcomes){status.wrong++;flight=null;return;}
    if(flight.late){flight=null;return;}
    flight.answer=outcomes;
  }
  function reset(){
    retired=lastKey;
    status=looksOff("");flight=null;latest=null;silent=0;
    heard=status.state+status.reason;
  }
  return {look,answer,reset,status:()=>({...status,machines:[...status.machines]}),latest:()=>latest};
}

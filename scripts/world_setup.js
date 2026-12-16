// @ts-check
import * as LW from "./living_world.js";
import {droneCore,placeChargers,placeDeliveryPoints} from "./drone.js";
import {cityGround} from "./ground.js";
import {kerbFinder} from "./kerb.js";

export const STEPS_PER_SECOND=60,STEP_S=1/STEPS_PER_SECOND,LOOK_STEPS=6,FRAME_CAP_S=.1;
export const PLANNER=Object.freeze({looks:6});
export const EYE=Object.freeze({width:160,height:96});
export const LIFE_HIDDEN_M=112;
const blank=new Uint8Array(EYE.width*EYE.height*4);

/** @param {unknown} site */
export function prepareSite(site){
  return placeDeliveryPoints(placeChargers(site));
}

/**
 * @param {number} carry
 * @param {number} wallSeconds
 * @param {number} rate
 */
export function stepsFor(carry,wallSeconds,rate){
  const owed=carry+Math.min(Math.max(wallSeconds,0),FRAME_CAP_S)*rate*STEPS_PER_SECOND;
  const steps=Math.floor(owed+1e-9);
  return {steps,carry:Math.max(0,owed-steps)};
}

/** @param {number} looks */
export function countingTimer(looks){
  let seen=0;
  return {timer:()=>++seen,sliceMs:looks,looks:()=>seen};
}

/**
 * @typedef {{pixels:Uint8Array|Uint8ClampedArray,width:number,height:number}} Frame
 * @typedef {{seed:number,start?:number[],kind?:string,label?:string,city?:{slug?:string,area?:number,scale?:number}}} Site
 * @typedef {{record:(event:unknown)=>void,enrol:(vehicle:{id:string,kind:string})=>{accepted:boolean,reason?:string}}} Ledger
 * @typedef {{T:object,site:Site,assets:Map<string,unknown>,parent:object,host:{clientWidth:number,clientHeight:number},camera:object,view?:object,
 *   drones?:number,charge?:{drones:number[]|null}|null,start:number,weather?:unknown,looks?:number,
 *   record?:(event:unknown)=>void,report?:(status:unknown)=>void,ledger?:Ledger|null,eyes?:()=>Frame|null,hidden?:()=>boolean,yaw?:number}} WorldOptions
 */

/** @param {WorldOptions} options */
export function createWorld({T,site,assets,parent,host,camera,view={},drones=6,charge=null,start,weather=null,looks=PLANNER.looks,
  record=()=>{},report=()=>{},ledger=null,eyes=()=>null,hidden=()=>false,yaw=site.start?.[2]??0}){
  if(!Number.isFinite(start))throw Error("a world needs its starting time");
  const planner=countingTimer(looks);
  const core=droneCore({site,random:LW.rng(LW.hash(site.seed,"parcels")),count:drones,yaw,record,report,levels:charge?.drones??undefined,ledger,
    timer:planner.timer,sliceMs:planner.sliceMs});
  /** @type {{poses:{x:number,z:number}[]}|null} */
  let machinesOnGround=null;
  const hiddenFrom=site.city?LIFE_HIDDEN_M*(site.city.scale??1):0;
  const focus=()=>(machinesOnGround?.poses??[]).map(p=>({x:p.x,z:p.z}));
  /** @type {(x:number,y:number,z:number)=>boolean} */
  const unseen=(x,y,z)=>!(machinesOnGround?.poses??[]).some(p=>Math.hypot(p.x-x,p.z-z)<hiddenFrom);
  const ground=site.city?cityGround(T,{...view,site,parent,assets,host,camera,motion:true,hidden,watch:()=>core.fleet.focus,unseen,focus}):null;
  machinesOnGround=ground;
  const joined=ground?ground.join({join:(/** @type {{net:object,dock:object}} */ vehicle)=>core.fleet.join(vehicle,kerbFinder(vehicle.net,vehicle))}):[];
  core.fleet.send("survey");
  /** @type {Set<(second:number)=>void>} */
  const seconds=new Set();
  let count=0,carry=0;
  const machines=()=>[...core.fleet.vehicles.filter(v=>v.kind==="drone"),...(ground?.machines??[])];
  const header={
    seed:site.seed,
    site:{kind:site.kind??null,city:site.city?.slug??null,area:site.city?.area??null,label:site.label??null},
    start,weather,
    charge:{drones:core.energy.snapshot(core.poses).charge,ground:Object.fromEntries((ground?.machines??[]).map(v=>[v.id,v.charge]))},
    step:{seconds:STEP_S,perSecond:STEPS_PER_SECOND,lookEvery:LOOK_STEPS},
    planner:{looks,timer:"counting: each look at the planner's clock counts one, and a step's planning ends after the given number of looks"},
    life:{focus:"ground machines",hiddenBeyondM:LIFE_HIDDEN_M},
    machines:{drones:core.poses.map((_,i)=>"D"+(i+1)),ground:(ground?.machines??[]).map(v=>({id:v.id,kind:v.kind,joined:joined.some(j=>j.id===v.id&&j.accepted)}))}
  };
  function look(){
    if(!core.fleet.scanning)return;
    const frame=eyes();
    core.fleet.observe(frame?.pixels??blank,frame?.width??EYE.width,frame?.height??EYE.height);
  }
  function step(){
    ground?.tick(STEP_S);
    core.step(STEP_S);
    count++;
    if(count%LOOK_STEPS===0)look();
    if(count%STEPS_PER_SECOND===0)for(const listener of seconds)listener(count/STEPS_PER_SECOND);
  }
  /**
   * @param {number} wallSeconds
   * @param {number} rate
   */
  function advance(wallSeconds,rate){
    const owed=stepsFor(carry,wallSeconds,rate);
    carry=owed.carry;
    for(let k=0;k<owed.steps;k++)step();
    return {steps:owed.steps,alpha:carry};
  }
  /** @param {number} total */
  function run(total){
    const target=Math.round(total*STEPS_PER_SECOND);
    while(count<target)step();
  }
  return {
    header,site,core,ground,joined,machines,step,advance,run,
    time:()=>count/STEPS_PER_SECOND,
    get count(){return count;},
    get alpha(){return carry;},
    looks:planner.looks,
    /** @param {(second:number)=>void} listener */
    onSecond(listener){seconds.add(listener);return ()=>seconds.delete(listener);},
    dispose(){ground?.dispose();seconds.clear();}
  };
}

// @ts-check
import * as LW from "./living_world.js";
import {droneCore,placeChargers,placeDeliveryPoints} from "./drone.js";
import {placeProps} from "./city_props.js";
import {placeStreetParts} from "./street_parts.js";
import {cityGround} from "./ground.js";
import {kerbFinder} from "./kerb.js";

export const STEPS_PER_SECOND=60,STEP_S=1/STEPS_PER_SECOND,LOOK_STEPS=6,FRAME_CAP_S=.1;
export const PLANNER=Object.freeze({looks:6,asked:12,askedSteps:6});
export const EYE=Object.freeze({width:160,height:96});
export const LIFE_HIDDEN_M=112;
const blank=new Uint8Array(EYE.width*EYE.height*4);

/** @param {unknown} value @returns {unknown} */
const copied=value=>value===null||value===undefined?null:structuredClone(value);
/** @param {unknown} weather @returns {unknown} */
const airOf=weather=>typeof weather==="object"&&weather!==null&&"air" in weather?weather.air??null:null;

/** @param {unknown} site @param {unknown} [manifest] */
export function prepareSite(site,manifest=null){
  return placeStreetParts(placeProps(placeDeliveryPoints(placeChargers(site)),manifest),manifest);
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

/**
 * @param {number} looks
 * @param {number} asked
 */
export function countingTimer(looks,asked=looks){
  if(!Number.isInteger(looks)||!Number.isInteger(asked)||looks<1||asked%looks!==0)throw Error("the looks for an asked plan must be a whole multiple of the usual looks");
  const weight=asked/looks;
  let seen=0,ticks=0,pressing=false;
  return {
    timer:()=>{seen++;return ticks+=pressing?1:weight;},
    sliceMs:asked,
    looks:()=>seen,
    /** @param {boolean} on */
    press(on){pressing=on;},
    get pressing(){return pressing;}
  };
}

/**
 * @typedef {{pixels:Uint8Array|Uint8ClampedArray,width:number,height:number}} Frame
 * @typedef {{seed:number,start?:number[],kind?:string,label?:string,population?:number|null,city?:{slug?:string,area?:number,scale?:number}}} Site
 * @typedef {{record:(event:unknown)=>void,enrol:(vehicle:{id:string,kind:string})=>{accepted:boolean,reason?:string}}} Ledger
 * @typedef {{T:object,site:Site,assets:Map<string,unknown>,parent:object,host:{clientWidth:number,clientHeight:number},camera:object,view?:object,
 *   drones?:number,charge?:{drones:number[]|null}|null,start:number,weather?:unknown,bodies?:(()=>unknown[])|null,looks?:number,asked?:number,
 *   record?:(event:unknown)=>void,report?:(status:unknown)=>void,ledger?:Ledger|null,eyes?:(()=>Frame|null)|null,hidden?:()=>boolean,yaw?:number}} WorldOptions
 */

/** @param {WorldOptions} options */
export function createWorld({T,site,assets,parent,host,camera,view={},drones=6,charge=null,start,weather=null,bodies=null,looks=PLANNER.looks,asked=PLANNER.asked,
  record=()=>{},report=()=>{},ledger=null,eyes=null,hidden=()=>false,yaw=site.start?.[2]??0}){
  if(!Number.isFinite(start))throw Error("a world needs its starting time");
  let weatherNow=copied(weather);
  /** @type {{value:unknown}|null} */
  let offered=null;
  const planner=countingTimer(looks,asked);
  let askedAt=-1,askedHeard=false;
  function urge(){planner.press(true);askedAt=count;askedHeard=false;}
  const core=droneCore({site,random:LW.rng(LW.hash(site.seed,"parcels")),count:drones,yaw,record,report,levels:charge?.drones??undefined,ledger,
    air:()=>airOf(weatherNow),bodies,timer:planner.timer,sliceMs:planner.sliceMs,urge});
  /** @type {{poses:{x:number,z:number}[]}|null} */
  let machinesOnGround=null;
  const hiddenFrom=site.city?LIFE_HIDDEN_M*(site.city.scale??1):0;
  const focus=()=>(machinesOnGround?.poses??[]).map(p=>({x:p.x,z:p.z}));
  /** @type {(x:number,y:number,z:number)=>boolean} */
  const unseen=(x,y,z)=>!(machinesOnGround?.poses??[]).some(p=>Math.hypot(p.x-x,p.z-z)<hiddenFrom);
  /** @type {object} */
  const gathering={unseen,focus};
  const ground=site.city?cityGround(T,{...view,...gathering,site,parent,assets,host,camera,motion:true,hidden,watch:()=>core.fleet.focus}):null;
  machinesOnGround=ground;
  const joined=ground?ground.join({join:(/** @type {{net:object,dock:object}} */ vehicle)=>core.fleet.join(vehicle,kerbFinder(vehicle.net,vehicle))}):[];
  core.fleet.send("survey");
  /** @type {Set<(second:number)=>void>} */
  const seconds=new Set();
  /** @type {Set<(second:number,weather:unknown)=>void>} */
  const weathers=new Set();
  let count=0,carry=0,scans=0;
  const machines=()=>[...core.fleet.vehicles.filter(v=>v.kind==="drone"),...(ground?.machines??[])];
  const header={
    seed:site.seed,
    site:{kind:site.kind??null,population:site.population??null,city:site.city?.slug??null,area:site.city?.area??null,label:site.label??null},
    start,weather:copied(weatherNow),
    weatherChanges:"a reading offered by the page or the recorder is taken at the next whole fleet second and recorded with it",
    charge:{drones:core.energy.snapshot(core.poses).charge,ground:Object.fromEntries((ground?.machines??[]).map(v=>[v.id,v.charge]))},
    step:{seconds:STEP_S,perSecond:STEPS_PER_SECOND,lookEvery:LOOK_STEPS},
    planner:{looks,asked,askedSteps:PLANNER.askedSteps,timer:"counting: a step's planning ends after looks looks, or asked looks while a person's order is being planned"},
    life:{focus:"ground machines",hiddenBeyondM:LIFE_HIDDEN_M},
    vision:{every:LOOK_STEPS,frames:eyes?"drawn by the page":"blank",pads:core.space.pads.length,
      decides:"while drones scan labelled pads, the frame decides which label is read, so how long each check takes (2 or 5 looks), whether a parcel is confirmed or lost, and which drone the fleet locks onto"},
    machines:{drones:core.poses.map((_,i)=>"D"+(i+1)),ground:(ground?.machines??[]).map(v=>({id:v.id,kind:v.kind,joined:joined.some(j=>j.id===v.id&&j.accepted)}))}
  };
  function look(){
    if(!core.fleet.scanning)return;
    scans++;
    const frame=eyes?.()??null;
    core.fleet.observe(frame?.pixels??blank,frame?.width??EYE.width,frame?.height??EYE.height);
  }
  function settleAsked(/** @type {number} */ before){
    if(!planner.pressing)return;
    if(planner.looks()>before){askedHeard=true;return;}
    if(askedHeard||count-askedAt>PLANNER.askedSteps)planner.press(false);
  }
  /** @param {number} second */
  function takeWeather(second){
    if(!offered)return;
    const next=offered.value;
    offered=null;
    if(JSON.stringify(next)===JSON.stringify(weatherNow))return;
    weatherNow=next;
    for(const listener of weathers)listener(second,copied(next));
  }
  function step(){
    const before=planner.looks();
    ground?.tick(STEP_S);
    core.step(STEP_S);
    count++;
    settleAsked(before);
    if(count%LOOK_STEPS===0)look();
    if(count%STEPS_PER_SECOND!==0)return;
    const second=count/STEPS_PER_SECOND;
    takeWeather(second);
    for(const listener of seconds)listener(second);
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
    header,site,core,ground,joined,machines,step,advance,run,ask:core.ask,
    time:()=>count/STEPS_PER_SECOND,
    get count(){return count;},
    get alpha(){return carry;},
    get asking(){return planner.pressing;},
    get scans(){return scans;},
    get weather(){return copied(weatherNow);},
    /** @param {unknown} reading */
    offerWeather(reading){offered={value:copied(reading)};},
    /** @param {(second:number,weather:unknown)=>void} listener */
    onWeather(listener){weathers.add(listener);return ()=>weathers.delete(listener);},
    looks:planner.looks,
    /** @param {(second:number)=>void} listener */
    onSecond(listener){seconds.add(listener);return ()=>seconds.delete(listener);},
    dispose(){ground?.dispose();seconds.clear();weathers.clear();}
  };
}

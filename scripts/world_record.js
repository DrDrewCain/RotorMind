// @ts-check
import {senseGround} from "./fleet_sense.js";
import {SENSE_FIELDS,SENSE_PRIVILEGED} from "./rover_sense.js";
import {prepareSite} from "./world_setup.js";
import {citySiteOf} from "./city_scene.js";

export const RECORD_FORMAT="minimac-world-record",RECORD_VERSION=2;
export const TRACK_FIELDS=Object.freeze(["t","x","y","z","yaw","charge"]);
export const TRIP_FIELDS=Object.freeze(["t","id","kind","outcome","distance","energy","seconds","legs","quoted","job"]);
export const TABLES=Object.freeze({
  ground:Object.freeze({fields:SENSE_FIELDS,privileged:SENSE_PRIVILEGED,keyed:true}),
  tracks:Object.freeze({fields:TRACK_FIELDS,privileged:Object.freeze([]),keyed:true}),
  trips:Object.freeze({fields:TRIP_FIELDS,privileged:Object.freeze(["outcome","distance","energy","seconds","legs"]),keyed:false}),
  weather:Object.freeze({fields:Object.freeze(["t","weather"]),privileged:Object.freeze([]),keyed:false})
});

/**
 * @typedef {{x:number,y?:number,z:number,yaw?:number}} Pose
 * @typedef {import("./fleet_sense.js").GroundMachine&{kind:string,charge:number,pose:()=>Pose}} Machine
 * @typedef {{id:string,kind:string,outcome:string,distance:number,energy:number,seconds:number,legs:unknown,quoted:unknown,job:unknown}} Trip
 * @typedef {{header:object,scans:number,offerWeather:(reading:unknown)=>void,onWeather:(listener:(second:number,weather:unknown)=>void)=>()=>void,time:()=>number,onSecond:(listener:(second:number)=>void)=>()=>void,run:(seconds:number)=>void,
 *   ground:{machines:Machine[],life:unknown,kinds:{net:{obstacles:unknown,scale:number},fleet:{clock:number}}[]}|null,
 *   core:{poses:Pose[],energy:{charge:(i:number)=>number},fleet:{onTrip:(listener:(trip:Trip)=>void)=>()=>void}}}} World
 * @typedef {{fields:readonly string[],privileged:readonly string[],keyed:boolean}} Table
 * @typedef {{format:string,version:number,header:{world:object,seconds:number,scans:number,tables:Record<string,Table>},
 *   tables:{ground:Record<string,number[][]>,tracks:Record<string,number[][]>,trips:unknown[][],weather:[number,unknown][]}}} WorldRecord
 */

/** @type {Map<string,Table>} */
const known=new Map(Object.entries(TABLES));

const round=(/** @type {number} */ value)=>Math.round(value*1e6)/1e6;

/**
 * @param {unknown} layer
 * @param {{city:{slug:string,area?:number},label?:string}} request
 * @param {unknown} manifest
 * @param {number} seed
 */
export function citySiteFor(layer,request,manifest,seed){
  return prepareSite(citySiteOf(layer,{...request,seed},manifest),manifest);
}

/** @param {World} world */
function trackRow(world){
  const t=world.time();
  /** @type {[string,number[]][]} */
  const drones=world.core.poses.map((p,i)=>["D"+(i+1),[t,round(p.x),round(p.y??0),round(p.z),round(p.yaw??0),round(world.core.energy.charge(i))]]);
  /** @type {[string,number[]][]} */
  const ground=(world.ground?.machines??[]).map(machine=>{
    const p=machine.pose();
    return [machine.id,[t,round(p.x),round(p.y??0),round(p.z),round(p.yaw??0),round(machine.charge)]];
  });
  return [...drones,...ground];
}

/** @param {World} world */
export function watchWorld(world){
  /** @type {Record<string,number[][]>} */
  const ground={};
  /** @type {Record<string,number[][]>} */
  const tracks={};
  /** @type {unknown[][]} */
  const trips=[];
  /** @type {[number,unknown][]} */
  const weather=[];
  const senses=world.ground?senseGround(world.ground,{clock:world.time,keep:1}):null;
  const stopSecond=world.onSecond(()=>{
    for(const {id,row} of senses?.tick()??[])(ground[id]??=[]).push(row);
    for(const [id,row] of trackRow(world))(tracks[id]??=[]).push(row);
  });
  const stopTrips=world.core.fleet.onTrip(trip=>trips.push([world.time(),trip.id,trip.kind,trip.outcome,trip.distance,trip.energy,trip.seconds,trip.legs,trip.quoted,trip.job]));
  const stopWeather=world.onWeather((second,reading)=>weather.push([second,reading]));
  /** @param {number} seconds */
  function finish(seconds){
    stopSecond();stopTrips();stopWeather();
    const failed=senses?.summary().failed;
    if(failed)throw Error("sensing stopped: "+failed);
    /** @type {WorldRecord} */
    const record={format:RECORD_FORMAT,version:RECORD_VERSION,header:{world:world.header,seconds,scans:world.scans,tables:TABLES},tables:{ground,tracks,trips,weather}};
    return record;
  }
  return {finish};
}

/**
 * @param {World} world
 * @param {{seconds:number,weather?:{at:number,reading:unknown}[]}} options
 */
export function recordWorld(world,{seconds,weather=[]}){
  const watch=watchWorld(world);
  for(const change of [...weather].sort((a,b)=>a.at-b.at)){
    if(change.at>=seconds)break;
    world.run(change.at);
    world.offerWeather(change.reading);
  }
  world.run(seconds);
  return watch.finish(seconds);
}

/**
 * @param {unknown} value
 * @returns {value is Record<string,unknown>}
 */
const isObject=value=>typeof value==="object"&&value!==null&&!Array.isArray(value);

/**
 * @param {unknown} value
 * @returns {value is WorldRecord}
 */
export function isWorldRecord(value){
  if(!isObject(value)||value.format!==RECORD_FORMAT)throw Error("not a world record");
  if(value.version!==RECORD_VERSION)throw Error("world record version "+String(value.version)+" is not known to this reader");
  const header=value.header,tables=value.tables;
  if(!isObject(header)||!isObject(header.tables)||!isObject(tables))throw Error("a world record needs its header and tables");
  for(const name of new Set([...Object.keys(header.tables),...Object.keys(tables)])){
    const table=known.get(name),told=header.tables[name];
    if(!table)throw Error("unknown table "+name);
    if(!isObject(told))throw Error("table "+name+" is not declared in the header");
    if(JSON.stringify(told.fields)!==JSON.stringify(table.fields))throw Error("table "+name+" has fields this reader does not know");
    if(JSON.stringify(told.privileged)!==JSON.stringify(table.privileged))throw Error("table "+name+" marks other privileged fields");
  }
  return true;
}

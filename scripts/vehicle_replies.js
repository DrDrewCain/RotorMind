// @ts-check
import {reasonFor,UNEXPLAINED} from "./decision_view.js";

/** @typedef {import("./thoughts.js").Entry} Entry */
/** @typedef {import("./plain_command.js").PlainRequest} PlainRequest */
/** @typedef {import("./plain_command.js").Question} Question */
/** @typedef {{kind:string,label:string,arrived:boolean,carrying:boolean,winch:"pickup"|"drop"|null,from:string|null,to:string|null}} Job */
/** @typedef {{entry:Entry,earlier:Entry|null}} Decided */
/** @typedef {{how:"asked"|"dispatched"|"battery"|"charge asked",label:string,charge:number|null,charger:string|null,decided:Decided|null}} Cause */
/** @typedef {"settingDown"|"waitsBelow"|"setDown"|"staysDown"|"sinking"|"empty"} Grounding */
/** @typedef {{id:string,kind:string,charge:number|null,held:boolean,stationed:boolean,watching:boolean,down:Grounding|null,power:string|null,stuck:string|null,busy:boolean,x:number,z:number,job:Job|null,cause:Cause|null}} Vehicle */
/** @typedef {{name:string,colour:string|null,x:number,z:number,ordered:boolean}} Parcel */
/** @typedef {{vehicles:Vehicle[],followed:string|null,stopped:boolean,order:string|null,parcels:Parcel[],metresPerUnit:number}} Scene */
/** @typedef {{by:string|null,say:string}} Reply */
/** @typedef {Reply&{go?:{x:number,z:number,label:string},send?:string}} Plan */

const KIND_NAMES=Object.freeze(new Map([["D","Drone"],["R","Rover"],["W","Courier"]]));
export const FLEET_NAME="Fleet";

/** @param {string|null} id */
export function spokenId(id){
  const [,letter,number]=id?.match(/^([A-Z])(\d+)$/)??[];
  const kind=KIND_NAMES.get(letter??"");
  return kind&&number?kind+" "+number:id??FLEET_NAME;
}

/** @param {string} number @param {string} unit */
const counted=(number,unit)=>number+" "+unit+(Number(number)===1?"":"s");

/** @param {string} text */
export function natural(text){
  return text.replace(/\u00a0/g," ").replace(/(?<![\p{L}\p{N}])([DRW]\d+)\b(?! [A-Z])/gu,(_,id)=>spokenId(id))
    .replace(/(\d+(?:\.\d+)?) ?Wh\b/g,(_,n)=>counted(n,"watt hour")).replace(/(\d+(?:\.\d+)?) min\b/g,(_,n)=>counted(n,"minute"))
    .replace(/(\d+(?:\.\d+)?) s\b/g,(_,n)=>counted(n,"second")).replace(/(\d+(?:\.\d+)?) h\b/g,(_,n)=>counted(n,"hour"))
    .replace(/(\d+(?:\.\d+)?) m\b/g,(_,n)=>counted(n,"metre")).replace(/(\d) ?%/g,"$1 percent").replace(/ · /g,", ").replace(/\s+/g," ").trim();
}

/** @param {string} text */
const sentence=text=>/[.!?]$/.test(text)?text:text+".";
/** @param {number} metres */
const howFar=metres=>metres<1?"less than a metre":counted(String(Math.round(metres)),"metre");
const RELATIVE=/^(?:up|down|higher|lower|left|right|forwards?|back|backward) \d/;
const SEARCHED=/^(?:red|blue|green|yellow|purple|orange) parcel$/;

/** @param {string|null} order */
export function orderWords(order){
  if(order===null)return "waiting for an order";
  if(order==="Survey")return "surveying";
  if(order==="Home")return "flying home";
  if(SEARCHED.test(order))return "looking for the "+order;
  return (RELATIVE.test(order)?"flying ":"flying to ")+natural(order);
}

/** @param {string} order */
const placeWords=order=>order==="Home"?"home":RELATIVE.test(order)?"in place, "+natural(order)+" from where the order was given":"at "+natural(order);

/** @param {Scene} scene */
const watcherIn=scene=>scene.order!==null&&SEARCHED.test(scene.order)?scene.vehicles.find(one=>one.watching)??null:null;

/** @param {Scene} scene @param {Vehicle} vehicle */
function withFleet(scene,vehicle){
  const watcher=watcherIn(scene);
  if(watcher?.id===vehicle.id)return "I've found the "+scene.order+", and I'm watching it.";
  if(watcher)return "I'm with the fleet. "+spokenId(watcher.id)+" has found the "+scene.order+" and is watching it.";
  if(vehicle.stationed&&scene.order!==null)return "I'm "+placeWords(scene.order)+", as the fleet was ordered.";
  return "I'm "+orderWords(scene.order)+" with the fleet.";
}

/** @param {Scene} scene */
function fleetDoing(scene){
  const watcher=watcherIn(scene),free=scene.vehicles.filter(one=>isDrone(one)&&!one.job&&!one.down&&!powerWords(one));
  if(scene.stopped)return "The fleet is stopped.";
  if(watcher)return "We've found the "+scene.order+", and "+spokenId(watcher.id)+" is watching it.";
  if(scene.order!==null&&free.length>0&&free.every(one=>one.stationed))return "We're "+placeWords(scene.order)+".";
  return "We're "+orderWords(scene.order)+".";
}

/** @param {string} label */
function askedWords(label){
  if(label==="Home")return "I'm flying home because you asked.";
  if(label==="Holding")return "I'm holding here because you asked.";
  return "I'm flying to "+label+" because you sent me.";
}

/** @param {Decided|null} decided */
export function decisionWords(decided){
  if(!decided)return UNEXPLAINED;
  const reason=reasonFor(decided.entry.decision,decided.earlier);
  if(!reason)return UNEXPLAINED;
  return natural((decided.entry.decision.by==="minimac"?"RotorMind":"The planner")+" chose me. "+reason.sentence);
}

/** @param {Cause} cause */
export function causeWords(cause){
  if(cause.how==="asked")return cause.label==="Home"?"You sent me home.":cause.label==="Holding"?"You told me to hold here.":"You sent me to "+cause.label+".";
  if(cause.how==="charge asked")return "You sent me to charge.";
  if(cause.how==="battery")return "My battery was at "+(cause.charge??"an unrecorded")+" percent when the planner sent me to charge.";
  return cause.label+". "+decisionWords(cause.decided);
}

/** @param {Job} job */
function droneJob(job){
  if(job.kind==="hold")return "I'm holding here because you told me to.";
  if(job.kind==="home")return job.arrived?"I'm home.":"I'm flying home.";
  if(job.kind!=="deliver")return job.arrived?"I'm at "+job.label+".":"I'm flying to "+job.label+".";
  const pickup=job.from??"the pickup",drop=job.to??"the drop-off";
  if(job.winch==="pickup")return "I'm collecting a parcel at "+pickup+", for "+drop+".";
  if(job.winch==="drop")return "I'm setting my parcel down at "+drop+".";
  return job.carrying?"I'm carrying a parcel to "+drop+".":"I'm flying to "+pickup+" to collect a parcel for "+drop+".";
}

/** @param {Vehicle} vehicle */
function groundJob(vehicle){
  const job=vehicle.job;
  if(vehicle.stuck)return "I'm stuck: "+sentence(vehicle.stuck);
  if(!job)return vehicle.busy?"I have no delivery. I'm on my way back to my dock.":"I'm at my dock, waiting for a delivery.";
  return job.carrying?"I'm carrying a parcel to "+(job.to??"the drop-off")+".":"I'm on my way to "+(job.from??"the pickup")+" to collect a parcel for "+(job.to??"the drop-off")+".";
}

/** @param {Vehicle} vehicle */
export const isDrone=vehicle=>vehicle.kind==="drone";

/** @param {Vehicle} vehicle */
function powerWords(vehicle){
  const level=vehicle.charge===null?"":", at "+Math.round(vehicle.charge)+" percent",after=vehicle.job&&vehicle.job.kind!=="hold"?" After that: "+vehicle.job.label+".":"";
  if(vehicle.power==="charging")return "I'm charging"+level+"."+after;
  if(vehicle.power==="to charger")return "I'm going to a charger"+level+"."+after;
  if(vehicle.power==="queued")return "I'm going to wait for a free charging bay"+level+"."+after;
  return null;
}

/** @type {Readonly<Record<Grounding,string>>} */
const DOWN=Object.freeze({settingDown:"I'm setting down on the ground to save my battery until my way to a charger is clear.",
  waitsBelow:"I'm waiting in the air to set down: somebody is standing below.",
  sinking:"I've run out of charge, and I'm coming down where I am.",
  setDown:"I've set down on the ground to save my battery until my way to a charger is clear.",
  staysDown:"I'm staying on the ground. I have not enough charge to reach a charger.",empty:"I'm on the ground. I ran out of charge."});

/** @param {Scene} scene @param {Vehicle} vehicle */
export function doingWords(scene,vehicle){
  if(!isDrone(vehicle))return groundJob(vehicle);
  if(vehicle.down)return DOWN[vehicle.down];
  const charging=powerWords(vehicle);
  if(charging)return charging;
  const job=vehicle.job;
  if(vehicle.held)return "The fleet is stopped, so I'm holding."+(job&&job.kind!=="hold"?" My job is still: "+job.label+".":"");
  return job?droneJob(job):withFleet(scene,vehicle);
}

/** @param {Scene} scene @param {Vehicle} vehicle */
function whereWords(scene,vehicle){
  if(vehicle.job||vehicle.down||powerWords(vehicle)||vehicle.held)return doingWords(scene,vehicle);
  return isDrone(vehicle)?"I have no destination of my own. "+withFleet(scene,vehicle):groundJob(vehicle);
}

/** @param {Scene} scene @param {Vehicle} vehicle */
function whyWords(scene,vehicle){
  const cause=vehicle.cause?causeWords(vehicle.cause):null;
  if(vehicle.down)return DOWN[vehicle.down]+(cause?" Before that: "+cause:"");
  if(vehicle.held)return "The fleet is stopped, so I'm holding."+(cause?" Before that: "+cause:"");
  if(vehicle.job||vehicle.down||powerWords(vehicle))return cause??UNEXPLAINED;
  if(cause)return doingWords(scene,vehicle)+" My last job was: "+cause;
  return doingWords(scene,vehicle)+" "+UNEXPLAINED;
}

/** @param {Scene} scene @param {Vehicle} vehicle @param {Question} about */
export function answerWords(scene,vehicle,about){
  if(about==="why")return whyWords(scene,vehicle);
  if(about==="where")return whereWords(scene,vehicle);
  if(about==="charge")return vehicle.charge===null?"I have no charge reading.":"My battery is at "+Math.round(vehicle.charge)+" percent.";
  return doingWords(scene,vehicle);
}

/** @param {Vehicle} vehicle */
function assignedWords(vehicle){
  const job=vehicle.job;
  if(job?.kind!=="deliver")return null;
  if(job.carrying)return "I already have my parcel aboard, and I'm taking it to "+(job.to??"the drop-off")+".";
  return "I'm already assigned the parcel at "+(job.from??"the pickup")+", so I'm keeping to that one.";
}

/** @param {Scene} scene @param {Vehicle} vehicle @param {string|null} colour @returns {Omit<Plan,"by">} */
function toParcel(scene,vehicle,colour){
  const assigned=colour===null?assignedWords(vehicle):null;
  if(assigned)return {say:assigned+(vehicle.held?" The fleet is stopped; say carry on and I'll continue.":"")};
  if(!isDrone(vehicle))return {say:"I only take deliveries the planner gives me, so I can't be sent to a parcel by command."};
  const among=scene.parcels.filter(parcel=>colour===null||parcel.colour===colour);
  if(!among.length)return {say:colour===null?"There is no parcel waiting here.":"There is no "+colour+" parcel here."};
  /** @param {Parcel} parcel */
  const metres=parcel=>Math.hypot(parcel.x-vehicle.x,parcel.z-vehicle.z)*scene.metresPerUnit;
  const nearest=among.reduce((best,parcel)=>metres(parcel)<metres(best)?parcel:best);
  if(vehicle.job?.kind==="typed"&&vehicle.job.label===nearest.name)return {say:vehicle.job.arrived?"I'm already at "+nearest.name+".":"I'm already flying to "+nearest.name+"."};
  const chosen=colour!==null?"":among.length===1?" It is the only one waiting.":" I had none assigned, and it is the nearest of "+among.length+" waiting.";
  const only=nearest.ordered?" The planner still decides who delivers it.":"";
  return {go:{x:nearest.x,z:nearest.z,label:nearest.name},say:"I'm flying to "+nearest.name+", "+howFar(metres(nearest))+" away."+chosen+only};
}

/** @param {Vehicle} vehicle */
function deliverWords(vehicle){
  const job=vehicle.job;
  if(job?.kind!=="deliver")return "I have no parcel to deliver. The planner gives out the deliveries.";
  if(job.carrying)return "I'm already taking my parcel to "+(job.to??"the drop-off")+".";
  return "I still have to collect it at "+(job.from??"the pickup")+". Then I'll take it to "+(job.to??"the drop-off")+".";
}

/** @type {Readonly<Record<"home"|"stop"|"charge",readonly [string,string]>>} */
const ORDERS=Object.freeze({home:["come home","I'm flying home because you asked."],stop:["stop","I'm holding here because you asked."],charge:["charge","I'm going to charge because you asked."]});

/** @param {Scene} scene @param {Vehicle} vehicle */
function rejoined(scene,vehicle){
  if(vehicle.stationed||watcherIn(scene))return "I'm back with the fleet because you asked. "+withFleet(scene,vehicle);
  return "I'm "+orderWords(scene.order)+" with the fleet again because you asked.";
}

/** @param {Scene} scene @param {Vehicle} vehicle @returns {Omit<Plan,"by">} */
function carryOn(scene,vehicle){
  if(scene.stopped)return {say:"The whole fleet is stopped, so I can't carry on alone. Say carry on without a name to start every drone again."};
  if(vehicle.down)return {say:"I can't carry on yet. "+DOWN[vehicle.down]};
  const job=vehicle.job;
  if(job&&(job.kind==="hold"||job.arrived&&(job.kind==="home"||job.kind==="typed")))return {send:vehicle.id+" back to survey",say:rejoined(scene,vehicle)};
  return {say:"Nothing is holding me up. "+doingWords(scene,vehicle)};
}

/** @param {Scene} scene @param {Vehicle} vehicle @param {PlainRequest} request @returns {Omit<Plan,"by">} */
function planFor(scene,vehicle,request){
  if(request.kind==="ask")return {say:answerWords(scene,vehicle,request.about)};
  if(request.kind==="negated")return {say:"I haven't changed anything. "+doingWords(scene,vehicle)};
  if(request.kind==="parcel")return toParcel(scene,vehicle,request.colour);
  if(request.kind==="deliver")return {say:deliverWords(vehicle)};
  if(!isDrone(vehicle))return {say:"I take deliveries only from the planner, so I can't follow that order. "+doingWords(scene,vehicle)};
  if(request.action==="resume")return carryOn(scene,vehicle);
  const [words,say]=ORDERS[request.action];
  return {send:vehicle.id+" "+words,say};
}

/** @type {Readonly<Record<"home"|"stop"|"resume"|"charge",string>>} */
const FOR_ALL=Object.freeze({home:"all drones home",stop:"stop",resume:"resume",charge:"all drones charge"});

/** @param {PlainRequest} request @returns {string|null} */
export function fleetOrder(request){
  if(request.kind!=="order")return null;
  const everyone=request.who==="all"||request.who===null&&(request.action==="stop"||request.action==="resume");
  return everyone?FOR_ALL[request.action]:null;
}

/** @param {Scene} scene @param {PlainRequest} request @returns {Plan} */
export function planOf(scene,request){
  if(request.who==="all"){
    if(request.kind==="negated")return {by:null,say:"Nothing was changed."};
    if(request.kind==="ask")return {by:null,say:fleetDoing(scene)+(scene.stopped?"":" Name one vehicle to ask it more.")};
    return {by:null,say:"Name one drone for that, for example Drone 1."};
  }
  const id=request.who??scene.followed,vehicle=scene.vehicles.find(one=>one.id===id);
  if(!vehicle)return {by:null,say:id===null?"Name the vehicle you mean, for example Drone 1.":"There is no "+spokenId(id)+" here."};
  return {by:vehicle.id,...planFor(scene,vehicle,request)};
}

/** @typedef {Record<string,unknown>&{event?:unknown}} Row */
/** @param {Row} row @returns {string|null} */
export function vehicleOf(row){
  if(typeof row.vehicle==="string")return row.vehicle;
  return typeof row.drone==="number"?"D"+row.drone:null;
}

/** @param {unknown} value */
const written=value=>typeof value==="string"?value:"";

/** @param {string} why */
const because=why=>why?" Reason: "+sentence(why):"";

/** @param {Row} row @param {Decided|null} decided @returns {string|null} */
export function changeWords(row,decided){
  const label=written(row.command),why=natural(written(row.reason));
  if(row.event==="dispatch")return row.asked?askedWords(label):"New job: "+label+". "+decisionWords(decided);
  if(row.event==="charge")return row.asked?"I'm going to charger "+written(row.charger)+" because you asked.":"I'm going to charge at "+written(row.charger)+". My battery is at "+String(row.charge)+" percent."+(row.queued?" Every bay is taken, so I'll wait for one.":"");
  if(row.event==="delivered")return "Delivered: "+label+(typeof row.seconds==="number"?", "+natural(Math.round(row.seconds)+" s")+" after it was ordered.":".");
  if(row.event==="failed")return "I could not finish my job: "+label+"."+because(why);
  if(row.event==="released")return "I gave my job back: "+label+"."+(why?because(why):" I had not reached the pickup in time.");
  if(row.event==="cancelled")return "Called off: "+label+"."+because(why);
  if(row.event==="setDown")return DOWN.settingDown;
  if(row.event==="staysDown")return DOWN.staysDown;
  if(row.event==="empty")return DOWN.sinking;
  return null;
}

/** @param {readonly Row[]} rows @returns {string|null} */
export function fleetWords(rows){
  const last=rows.findLast(row=>row.event==="hold"||row.event==="resumed"||row.event==="command");
  if(!last)return null;
  if(last.event==="hold")return "We're holding because you asked.";
  if(last.event==="resumed")return "We're carrying on: "+written(last.command)+".";
  return "We're "+orderWords(written(last.command))+" because you asked.";
}

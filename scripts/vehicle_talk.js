// @ts-check
import {earlierId} from "./decision_view.js";
import {changeWords,fleetOrder,fleetWords,natural,planOf,vehicleOf} from "./vehicle_replies.js";

/** @typedef {import("./vehicle_replies.js").Row} Row */
/** @typedef {import("./vehicle_replies.js").Scene} Scene */
/** @typedef {import("./vehicle_replies.js").Vehicle} Vehicle */
/** @typedef {import("./vehicle_replies.js").Job} Job */
/** @typedef {import("./vehicle_replies.js").Cause} Cause */
/** @typedef {import("./vehicle_replies.js").Decided} Decided */
/** @typedef {import("./thoughts.js").Entry} Entry */
/** @typedef {import("./plain_command.js").PlainRequest} PlainRequest */
/** @typedef {{x:number,z:number}} Spot */
/** @typedef {{id:string,kind:string,from?:{name?:string,x:number,z:number}|null,to?:{name?:string}|null,status:string,vehicle:string|null}} Order */
/** @typedef {{id:string,kind:string,charge?:number,busy:boolean,standing?:boolean,pose:()=>Spot&{y:number}}} FleetVehicle */
/** @typedef {{index:number,id:string|null,label:string,arrived:boolean,kind:string,carrying:boolean,winch:{stage:string}|null}} Errand */
/** @typedef {{x:number,z:number,color:readonly [string,number,number]}} Labelled */
/**
 * @typedef {{vehicles:FleetVehicle[],errands:Errand[],stopped:boolean,energy:{drones:string[]},core:{packages:Labelled[]},poses:unknown[],
 *   ledger?:{orders:(limit:number)=>Order[]}|null,send:(text:string)=>string|null,sendTo:(numbers:number[],x:number,z:number,label:string)=>string|null,status:()=>void}} Fleet
 */
/** @typedef {{find:(order:string,machine:string)=>Entry|null,entry:(id:string)=>Entry|null}} Decisions */
/** @typedef {{by:string|null,kind:string,text:string,shown?:boolean}} Said */
/** @typedef {{how:Cause["how"],order:string|null,label:string,charge:number|null,charger:string|null}} Kept */
/** @typedef {{asked:string|null,rows:Row[]}} Heard */

/** @param {unknown} value */
const text=value=>typeof value==="string"?value:"";
/** @param {unknown} value */
const orNull=value=>typeof value==="string"?value:null;

/** @param {Row} row @returns {Kept|null} */
function causeIn(row){
  if(row.event==="dispatch")return {how:row.asked?"asked":"dispatched",order:orNull(row.id),label:text(row.command),charge:null,charger:null};
  if(row.event!=="charge")return null;
  return {how:row.asked?"charge asked":"battery",order:null,label:"",charge:typeof row.charge==="number"?row.charge:null,charger:orNull(row.charger)};
}

/** @param {Row} row @param {number} drones */
const forWholeFleet=(row,drones)=>row.event==="command"&&!row.id&&row.agents===drones&&!/^D\d+ (?:to |back |D\d)/.test(text(row.command));

/**
 * @param {{fleet:()=>Fleet|null,followed:()=>string|null,watching:()=>boolean,decisions:Decisions,say:(said:Said)=>void,
 *   stuck?:(id:string)=>string|null,scale?:()=>number,later?:(run:()=>void)=>void}} options
 */
export function createTalk({fleet,followed,watching,decisions,say,stuck=()=>null,scale=()=>1,later=queueMicrotask}){
  /** @type {Map<string,{sent:Kept|null,charge:Kept|null,last:Kept}>} */
  const causes=new Map();
  /** @type {Map<string,{how:"setDown"|"staysDown"|"empty",y:number}>} */
  const downs=new Map();
  /** @type {string|null} */
  let order=null;
  /** @type {Heard|null} */
  let heard=null;
  /** @type {Row[]} */
  let changes=[];

  /** @param {string|null} job @param {string} machine @returns {Decided|null} */
  function decidedFor(job,machine){
    const entry=job===null?null:decisions.find(job,machine);
    if(!entry)return null;
    const before=earlierId(entry.decision);
    return {entry,earlier:before===null?null:decisions.entry(before)};
  }
  /** @param {string} id @param {boolean} charging @param {string|null} job @param {boolean} working @returns {Cause|null} */
  function causeOf(id,charging,job,working){
    const known=causes.get(id);
    if(!known)return null;
    const kept=charging?known.charge:working?known.sent:known.last;
    if(!kept||!charging&&working&&kept.order!==job)return null;
    return {how:kept.how,label:kept.label,charge:kept.charge,charger:kept.charger,decided:decidedFor(kept.order,id)};
  }
  /** @param {FleetVehicle} vehicle @param {Fleet} handle @param {Order[]} orders @returns {Job|null} */
  function jobOf(vehicle,handle,orders){
    const errand=vehicle.kind==="drone"?handle.errands.find(one=>"D"+(one.index+1)===vehicle.id):null;
    const booked=errand?orders.find(one=>one.id===errand.id):orders.find(one=>one.vehicle===vehicle.id&&(one.status==="assigned"||one.status==="carrying"));
    if(vehicle.kind==="drone"&&!errand||!errand&&!booked)return null;
    const from=booked?.from?.name??null,to=booked?.to?.name??null,stage=errand?.winch?.stage;
    return {kind:errand?.kind??booked?.kind??"deliver",label:errand?.label??to??"a delivery",arrived:errand?.arrived??false,
      carrying:errand?errand.carrying:booked?.status==="carrying",winch:stage==="pickup"||stage==="drop"?stage:null,from,to};
  }
  /** @param {FleetVehicle} vehicle @param {Fleet} handle @param {Order[]} orders @returns {Vehicle} */
  function vehicleIn(vehicle,handle,orders){
    const drone=vehicle.kind==="drone",index=drone?Number(vehicle.id.slice(1))-1:-1,power=drone?handle.energy.drones[index]??null:null;
    const job=jobOf(vehicle,handle,orders),{x,y,z}=vehicle.pose(),down=downs.get(vehicle.id);
    const booked=drone?handle.errands.find(one=>one.index===index)?.id??null:orders.find(one=>one.vehicle===vehicle.id&&(one.status==="assigned"||one.status==="carrying"))?.id??null;
    const charging=power==="charging"||power==="to charger"||power==="queued";
    return {id:vehicle.id,kind:vehicle.kind,charge:vehicle.charge??null,held:vehicle.standing??false,down:down&&Math.abs(down.y-y)<.05?down.how:null,power,stuck:drone?null:stuck(vehicle.id),busy:vehicle.busy,x,z,job,
      cause:causeOf(vehicle.id,charging,booked,job!==null)};
  }
  /** @param {Fleet} handle @returns {Scene} */
  function sceneOf(handle){
    const orders=handle.ledger?.orders(Infinity)??[];
    const labelled=handle.core.packages.map(({x,z,color:[colour]})=>({name:"the "+colour+" parcel",colour,x,z,ordered:false}));
    const waiting=orders.flatMap(one=>one.kind==="deliver"&&one.status==="waiting"&&one.from?[{name:"the parcel at "+(one.from.name??"the pickup"),colour:null,x:one.from.x,z:one.from.z,ordered:true}]:[]);
    return {vehicles:handle.vehicles.map(vehicle=>vehicleIn(vehicle,handle,orders)),followed:followed(),stopped:handle.stopped,order,parcels:[...waiting,...labelled],metresPerUnit:1/scale()};
  }
  /** @param {string|null} by @param {string} words @param {boolean} [shown] */
  function speak(by,words,shown=true){
    const vehicle=fleet()?.vehicles.find(one=>one.id===by);
    try{say({by:vehicle?.id??null,kind:vehicle?.kind??"drone",text:words,shown});}catch{}
  }
  /** @template T @param {()=>T} run @returns {{result:T,rows:Row[]}} */
  function listened(run){
    const own={asked:null,rows:[]},outer=heard;
    heard=own;
    try{return {result:run(),rows:own.rows};}
    finally{heard=outer;}
  }
  /** @param {readonly Row[]} rows @param {string|null} id */
  const wordsFor=(rows,id)=>rows.flatMap(row=>vehicleOf(row)===id?[changeWords(row,decidedFor(orNull(row.id),id??""))]:[]).filter(words=>words!==null);
  /** @param {readonly Row[]} rows */
  function refusedIn(rows){
    const refused=rows.find(row=>row.event==="rejected"||row.event==="unrecognized");
    return refused?text(refused.message)||"The order was refused.":null;
  }
  /** @param {readonly Row[]} rows @param {string|null} answer @param {string|null} by */
  function tell(rows,answer,by){
    const refused=refusedIn(rows);
    if(refused!==null){speak(by,natural(answer??refused),answer===null);return;}
    if(rows.filter(row=>row.event==="charge").length>1){tellAll(rows,answer);return;}
    const sent=rows.findLast(row=>(row.event==="dispatch"||row.event==="charge")&&vehicleOf(row)!==null),waits=rows.findLast(row=>row.event==="waiting");
    const whole=wholeWords(rows.filter(row=>row.event!=="command"||forWholeFleet(row,fleet()?.poses.length??0))),extra=answer?" "+natural(answer):"";
    if(whole){speak(null,whole+extra);return;}
    const own=sent&&(vehicleOf(sent)===by||by===null)?sent:null;
    if(own){speak(vehicleOf(own),(changeWords(own,decidedFor(orNull(own.id),vehicleOf(own)??""))??"")+extra);return;}
    if(waits){speak(by,"That has to wait. "+natural(text(waits.message)));return;}
    if(answer)speak(by,natural(answer),false);
    else if(by!==null)speak(by,"Done, as you asked.");
  }
  function flush(){
    const rows=changes,id=followed();
    changes=[];
    if(!watching()||id===null)return;
    const words=[...new Set(wordsFor(rows,id))].slice(-2);
    if(words.length)speak(id,words.join(" "));
  }
  return {
    reset(){causes.clear();downs.clear();order=null;changes=[];},
    /** @param {Row} row */
    record(row){
      const id=vehicleOf(row),kept=causeIn(row),handle=fleet();
      if(id!==null&&kept){
        const known=causes.get(id);
        causes.set(id,{sent:row.event==="dispatch"?kept:known?.sent??null,charge:row.event==="charge"?kept:known?.charge??null,last:kept});
      }
      if(row.event==="command"&&!row.id&&(!handle||forWholeFleet(row,handle.poses.length)))order=text(row.command);
      const pose=handle?.vehicles.find(one=>one.id===id)?.pose();
      if(id!==null&&pose&&(row.event==="setDown"||row.event==="staysDown"||row.event==="empty"))downs.set(id,{how:row.event,y:pose.y});
      if(heard){heard.rows.push(row);return;}
      if(id===null)return;
      changes.push(row);
      if(changes.length===1)later(()=>{try{flush();}catch{}});
    },
    /** @template T @param {string|null} by @param {()=>T} run @param {(result:T)=>string|null} answerOf @returns {T} */
    answering(by,run,answerOf){
      const {result,rows}=listened(run);
      try{tell(rows,answerOf(result),by);}catch{}
      return result;
    },
    /** @param {PlainRequest} request @returns {boolean} */
    follow(request){
      const handle=fleet();
      if(!handle)return false;
      const all=fleetOrder(request);
      if(all!==null){
        const {result,rows}=listened(()=>handle.send(all));
        handle.status();
        tellAll(rows,result);
        return refusedIn(rows)===null;
      }
      const plan=planOf(sceneOf(handle),request),{go,send,by}=plan;
      if(!go&&send===undefined){speak(by,plan.say);return true;}
      const {result,rows}=listened(()=>go?handle.sendTo([Number(by?.slice(1))-1],go.x,go.z,go.label):send===undefined?null:handle.send(send));
      handle.status();
      const refused=result??refusedIn(rows);
      const given=wordsFor(rows.filter(row=>row.event==="released"||row.event==="cancelled"),by);
      speak(by,refused!==null?natural(refused):[plan.say,...given].join(" "));
      return refused===null;
    }
  };

  /** @param {readonly Row[]} rows */
  function wholeWords(rows){
    const words=fleetWords(rows),drivers=fleet()?.vehicles.some(one=>one.kind!=="drone");
    return words&&drivers&&rows.findLast(row=>row.event==="hold"||row.event==="resumed"||row.event==="command")?.event==="hold"?words+" This stops the drones only.":words;
  }
  /** @param {readonly Row[]} rows @param {string|null} answer */
  function tellAll(rows,answer){
    const refused=refusedIn(rows),sent=rows.filter(row=>row.event==="charge").map(vehicleOf);
    if(refused!==null){speak(null,natural(refused));return;}
    const words=wholeWords(rows)??(sent.length?"Going to charge because you asked: "+natural(sent.join(", "))+".":null);
    speak(null,[words,answer?natural(answer):null].filter(Boolean).join(" ")||"Nothing changed.");
  }
}

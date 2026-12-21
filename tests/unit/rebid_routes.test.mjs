import test from "node:test";
import assert from "node:assert/strict";
import {readFileSync} from "node:fs";
import {gunzipSync} from "node:zlib";
import {citySite} from "../../scripts/city_layer.js";
import {expedition,airspace,packagesFor,formation,createFleet,flownPath} from "../../scripts/flight.js";
import {placeChargers,createEnergy} from "../../scripts/energy.js";
import {placeDeliveryPoints,parcelKinds,hoverOver} from "../../scripts/delivery.js";
import {chooseVehicle} from "../../scripts/dispatch.js";
import * as LW from "../../scripts/living_world.js";

const manifest=JSON.parse(readFileSync(new URL("../../assets/models/manifest.json",import.meta.url)));
const storm={temperature:5,windSpeed:16,windGust:25,windToward:[1,0]};
const breeze={temperature:12,windSpeed:3,windGust:4,windToward:[0,1]};
const frame=1/60,checkFrames=15;

function counting(space){
  const counted={...space,samples:0};
  counted.height=(x,z)=>{counted.samples++;return space.height(x,z);};
  return counted;
}

function chicagoInStorm(){
  const layer=JSON.parse(gunzipSync(readFileSync(new URL("../../assets/cities/chicago-downtown.json.gz",import.meta.url))));
  const site=placeDeliveryPoints(placeChargers(citySite(layer,{manifest,label:"Chicago",seed:2})));
  const space=airspace(site,packagesFor(site,LW.rng(LW.hash(site.seed,"parcels"))));
  const from=site.points.find(point=>point.role==="pickup"),to=site.points.find(point=>point.role==="drop");
  const fleetOf=()=>{
    const counted=counting(space),rows=[];
    const fleet=createFleet(counted,formation(space,space.home,6).map(p=>({...p,yaw:0})),row=>rows.push(row),()=>{},{energy:createEnergy(space,6,{}),air:()=>storm});
    return {counted,fleet,rows};
  };
  return {space,from,to,fleetOf};
}

function ticks(fleets,count){
  for(let n=0;n<count;n++)for(const {fleet} of fleets)fleet.tick(frame);
}

test("drones standing still and an order the wind holds back: after the first pricing, pricing it again at each energy check samples the terrain for no route",()=>{
  const {space,from,to,fleetOf}=chicagoInStorm();
  const holding=fleetOf(),idle=fleetOf();
  ticks([holding,idle],1);
  holding.fleet.deliver({id:"W1",kind:"deliver",from,to,parcel:parcelKinds[0],payload:1.2,due:3600});
  ticks([holding,idle],4*checkFrames);
  const before=[holding.counted.samples,idle.counted.samples];
  ticks([holding,idle],8*checkFrames);
  const extra=holding.counted.samples-before[0]-(idle.counted.samples-before[1]);
  const once=counting(space);
  flownPath(once,holding.fleet.vehicles[0].pose(),hoverOver(space,from.set));
  assert.ok(holding.rows.some(row=>row.event==="waiting"&&row.id==="W1"),"the order never waited");
  assert.ok(!holding.rows.some(row=>row.event==="dispatch"),"the order was dispatched, so nothing was priced again");
  assert.ok(once.samples>0,"one route takes no terrain samples, so the count shows nothing");
  assert.ok(extra<once.samples,"eight more energy checks of the held order took "+extra+" terrain samples beyond an idle fleet; one route alone takes "+once.samples);
});

function camp(){
  const site=placeDeliveryPoints(placeChargers(expedition("camp",11,"medium",LW.rng(11),manifest,{})));
  const space=airspace(site,packagesFor(site,LW.rng(LW.hash(site.seed,"parcels"))));
  const from=site.points.find(point=>point.role==="pickup"),to=site.points.find(point=>point.role==="drop");
  const weather={now:breeze};
  const fleetOf=()=>{
    const poses=formation(space,space.home,6).map(p=>({...p,yaw:0}));
    const fleet=createFleet(space,poses,()=>{},()=>{},{energy:createEnergy(space,6,{}),air:()=>weather.now});
    return {fleet,poses};
  };
  const order={id:"C1",kind:"deliver",parcel:parcelKinds[0],payload:1.2,due:3600,from:hoverOver(space,from.set),to:hoverOver(space,to.set)};
  return {site,space,weather,order,fleetOf};
}

const drones=fleet=>fleet.vehicles.filter(vehicle=>vehicle.kind==="drone");
const priced=(fleet,order)=>chooseVehicle(drones(fleet),{...order,at:fleet.clock}).bids;
const pathsOf=bids=>bids.map(offer=>offer.legs?.map(leg=>leg.path)??null);

test("a drone that moved, a pickup that moved, a heavier parcel, new weather and a lower ceiling are each priced as by a fleet that never priced before, and each route runs from where the drone now is to where the pickup now is",()=>{
  const {site,space,weather,order,fleetOf}=camp();
  const warm=fleetOf(),cold=fleetOf();
  for(let k=0;k<3;k++){priced(warm.fleet,order);ticks([warm,cold],checkFrames);}
  const kept=priced(warm.fleet,order);
  assert.deepEqual(kept,priced(cold.fleet,order),"the warm and the cold fleet differ before any change");
  const again=priced(warm.fleet,order);
  assert.notEqual(again[0].legs[0].path,kept[0].legs[0].path,"two pricings hand out the same route array, so one bid's change would reach the other");

  const firstOf=bids=>bids.find(offer=>offer.vehicle==="D1").legs[0].path;
  for(const [axis,step] of [["x",4],["z",-3],["y",1]]){
    const was=firstOf(priced(warm.fleet,order));
    for(const {poses} of [warm,cold])poses[0][axis]+=step;
    const moved=priced(warm.fleet,order);
    assert.deepEqual(moved,priced(cold.fleet,order),"after D1 moved along "+axis);
    assert.deepEqual(firstOf(moved),flownPath(space,warm.poses[0],order.from),"D1's route along "+axis+" is not the route from where D1 now is");
    if(axis!=="y")assert.notDeepEqual(firstOf(moved),was,"moving D1 along "+axis+" did not change its route, so the check shows nothing");
  }

  for(const [axis,step] of [["x",3],["z",-2]]){
    const shifted={...order,from:{...order.from,[axis]:order.from[axis]+step}};
    const bids=priced(warm.fleet,shifted);
    assert.deepEqual(bids,priced(cold.fleet,shifted),"after the pickup moved along "+axis);
    assert.deepEqual(firstOf(bids),flownPath(space,warm.poses[0],shifted.from),"D1's route is not the route to the pickup moved along "+axis);
  }

  const heavier={...order,payload:2.4};
  assert.deepEqual(priced(warm.fleet,heavier),priced(cold.fleet,heavier),"after the parcel got heavier");

  weather.now=storm;
  ticks([warm,cold],checkFrames);
  const stormy=priced(warm.fleet,order);
  assert.deepEqual(stormy,priced(cold.fleet,order),"after the weather changed");
  assert.ok(stormy.some(offer=>offer.cause==="wind"),"the storm reached no bid, so the check shows nothing");

  const before=pathsOf(priced(warm.fleet,order)),ceiling=site.ceiling;
  site.ceiling=2.5;
  try{
    const lowered=priced(warm.fleet,order);
    assert.deepEqual(lowered,priced(cold.fleet,order),"after the ceiling came down");
    assert.notDeepEqual(pathsOf(lowered),before,"the lower ceiling changed no route, so the check shows nothing");
  }finally{
    if(ceiling===undefined)delete site.ceiling;
    else site.ceiling=ceiling;
  }
});

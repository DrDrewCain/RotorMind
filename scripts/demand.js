// @ts-check
import {createOrderStream,createStandardStream} from "./delivery.js";

export const DEMAND={reference:{population:2664452,perHour:120},exponent:1.17,floorPerHour:4,pause:[20,60]};

/** @param {unknown} population */
export function ordersPerHour(population){
  if(typeof population!=="number"||!Number.isFinite(population)||population<=0)return null;
  const {reference,exponent,floorPerHour}=DEMAND;
  return Math.max(floorPerHour,reference.perHour*(population/reference.population)**exponent);
}

/** @param {unknown} population */
function paceFor(population){
  const rate=ordersPerHour(population);
  if(rate===null)return {express:{},standard:{}};
  const slower=Math.max(1,DEMAND.reference.perHour/rate);
  return {express:{every:3600/rate},standard:{pause:DEMAND.pause.map(seconds=>seconds*slower)}};
}

/**
 * Vary demand without copying the site. Mapped geometry and distance scale
 * live on a non-enumerable property.
 * @param {{seed?:unknown,population?:unknown}} site
 * @param {unknown} [orderSeed]
 */
export function orderStreams(site,orderSeed=site.seed){
  const seed=typeof orderSeed==="number"&&Number.isFinite(orderSeed)?orderSeed:1,pace=paceFor(site.population);
  return {express:createOrderStream(site,{seed,...pace.express}),standard:createStandardStream(site,{seed,...pace.standard})};
}

import test from "node:test";
import assert from "node:assert/strict";
import {placeRequest,homeRequest,HOME_CITY} from "../../scripts/city_layer.js";

const cities=[{slug:"chicago-downtown",name:"Chicago",aliases:["Chicago Loop"],center:[41.88,-87.63],areas:[{name:"Downtown"}]},
  {slug:"tokyo",name:"Tokyo",aliases:[],center:[35.68,139.76],areas:[{name:"Marunouchi"}]}];
const generic=(label,latitude)=>({kind:"city",size:"small",seed:5,label,profile:{latitude}});

test("a city with a map opens its map",()=>{
  const found=placeRequest(cities,"Tokyo",generic("Tokyo, Japan",35.7));
  assert.equal(found.city.slug,"tokyo");
  assert.equal("fallback" in found,false);
});

test("a city without a map is refused by name and never becomes an invented one",()=>{
  assert.deepEqual(placeRequest(cities,"Lusaka",generic("Lusaka, Zambia",-15.4)),{unmapped:"Lusaka, Zambia",label:"Lusaka, Zambia"});
  assert.deepEqual(placeRequest([],"Tokyo",generic("Tokyo, Japan",35.7)),{unmapped:"Tokyo, Japan",label:"Tokyo, Japan"});
});

test("choices, open country and unknown words pass through",()=>{
  const choices={choices:["Springfield, Illinois","Springfield, Missouri"]};
  assert.equal(placeRequest(cities,"Springfield",choices),choices);
  assert.equal(placeRequest(cities,"xyzzy",null),null);
});

test("the simulator opens on a mapped city, and has none when no map is there",()=>{
  assert.equal(homeRequest(cities).city.slug,HOME_CITY);
  assert.equal(homeRequest(cities.slice(1)).city.slug,"tokyo");
  assert.equal(homeRequest([]),null);
});

import test from "node:test";
import assert from "node:assert/strict";
import {existsSync,readFileSync,readdirSync} from "node:fs";
import {gunzipSync} from "node:zlib";
import {plainCommand,movesNothing,withoutPoliteness,answeredFirst,mayNameWorld} from "../../scripts/plain_command.js";
import {expedition,regions,worldRequest,command,airspace,packagesFor,understands} from "../../scripts/flight.js";
import {INTENTS} from "../../scripts/audio_intents.js";
import {placeIndex} from "../../scripts/places.js";
import {cityArea,cityLookup} from "../../scripts/city_layer.js";
import * as LW from "../../scripts/living_world.js";

const parcel=(who=null,colour=null)=>({who,kind:"parcel",colour});
const order=(action,who=null)=>({who,kind:"order",action});
const ask=(about,who=null)=>({who,kind:"ask",about});
const read=(wanted,...phrases)=>{for(const phrase of phrases)assert.deepEqual(plainCommand(phrase),wanted,phrase);};

test("the parcel is asked for in many ways, with or without a colour",()=>{
  read(parcel(),"head to the parcel","Head to the parcel.","go to the package","fly to the box","go get the parcel","go and fetch the parcel","please head to the parcel","can you go to the package please?","could you please pick up the parcel","go pick the parcel up","Fly over to the nearest parcel!","collect the parcel");
  read(parcel(null,"red"),"go get the red parcel","can you head to the red package","go to the red one");
});

test("a vehicle may be named first, last, by number word or by its short id",()=>{
  read(parcel("D3"),"D3, head to the parcel","d3 head to the parcel","drone 3 go to the package","Drone three, please fly to the box","send D3 to the parcel","tell drone 3 to head to the parcel","hey drone 3, can you go get the parcel?","head to the parcel, drone 3");
  read(parcel("D3","blue"),"D3, head to the blue parcel");
  read(parcel("R1"),"R1, go to the parcel","rover 1, go get the parcel");
  read(parcel("W2"),"walker 2 fetch the parcel","courier two, go to the package");
  read(parcel("all"),"all drones, head to the parcel");
});

test("delivering, coming back, stopping, carrying on and charging are understood",()=>{
  read({who:null,kind:"deliver"},"take it to the drop-off","deliver it","please deliver the parcel","bring it to the customer","drop it off");
  read({who:"D2",kind:"deliver"},"D2, take the parcel to the drop off point");
  read(order("home"),"come back","head home","can you come back home please","go back to base");
  read(order("stop"),"stop","hold on","wait a moment","stay there");
  read(order("resume"),"carry on","keep going","continue with your delivery");
  read(order("charge"),"go charge","go and recharge","head to the charger","charge your battery");
  read(order("charge","D4"),"D4, go charge","drone four go to the charger please");
  read(order("stop","all"),"everyone hold on");
});

test("questions are answered and never move anything",()=>{
  read(ask("why"),"why did you do that?","why are you going there?","why?","how come you are going there");
  read(ask("doing"),"what are you doing?","What are you up to","what's your status?");
  read(ask("where"),"where are you going?","where are you headed","where to?");
  read(ask("charge"),"how much battery do you have left?","what's your battery level");
  read(ask("why","D3"),"D3, why did you do that?","why did drone 3 go there?","why are you going there, D3?");
  read(ask("doing","R1"),"what is rover 1 doing?");
  for(const question of ["why did you go to the parcel?","why are you heading to the river?"])assert.ok(movesNothing(plainCommand(question)),question);
});

test("a negated order is read as negated, whoever it is for",()=>{
  read({who:null,kind:"negated"},"don't head to the parcel","don’t head to the parcel","do not go to the package","please don't get the parcel","never fly to the box","no, don't go there","can you not go to the parcel","dont stop","you shouldn't go to the parcel");
  read({who:"D3",kind:"negated"},"D3, don't head to the parcel","drone 3 do not go home","tell D3 not to go to the parcel","D3, please don't head to the parcel");
  for(const text of ["head to the parcel but not the red one","head to anything but the parcel","I would not go to the parcel","go to the parcel? no"])assert.notEqual(plainCommand(text)?.kind,"parcel",text);
});

test("politeness is taken off an order that is otherwise already known",()=>{
  assert.equal(withoutPoliteness("could you fly to Cloud Gate please"),"fly to cloud gate");
  assert.equal(withoutPoliteness("Drone three, could you go to Cloud Gate?"),"D3 go to cloud gate");
  assert.equal(withoutPoliteness("fly to Cloud Gate"),null);
  assert.equal(withoutPoliteness("D3 go to Cloud Gate"),null);
  assert.equal(withoutPoliteness("can you go to 12.5, -3"),"go to 12.5 -3");
});

const manifest=JSON.parse(readFileSync(new URL("../../assets/models/manifest.json",import.meta.url)));
const camp=()=>{
  const site=expedition("camp",11,"medium",LW.rng(11),manifest,{});
  return airspace(site,packagesFor(site,LW.rng(3)));
};

test("commands the simulator already takes are known to it, and new wording is not",()=>{
  const space=camp(),pose={x:0,y:3,z:0,yaw:0};
  for(const text of [...INTENTS.slice(1),"fly home","resume","stop","hold","survey","find the red parcel","head to the blue parcel","go to north grove","up 3 m","D3 go recharge","D5 come home","everyone back to survey"])assert.ok(understands(space,pose,text),text);
  for(const text of ["head to the parcel","go get the parcel","D3 head to the parcel","D3 head to the red parcel","fly to the box","hold on","carry on","come back","head home","go charge","deliver it","take it to the drop-off"])assert.ok(!understands(space,pose,text),text);
  assert.equal(command(space,pose,"head to the blue parcel").type,"search");
});

test("no place, zone, tag, region or world phrase is read as a question or a refusal, so none is taken before the old commands",()=>{
  const names=Object.keys(regions).flatMap(kind=>{
    const site=expedition(kind,11,"medium",LW.rng(11),manifest,{});
    return [regions[kind],...site.zones.map(zone=>zone.name),...site.tags];
  });
  for(const name of [...names,...INTENTS,"a large spider biome","show me a forest","a warehouse","real Ukraine","a canyon"])for(const text of [name,"go to "+name,"D3 go to "+name])assert.equal(plainCommand(text.replaceAll("_"," "))?.kind==="ask"||plainCommand(text)?.kind==="negated",false,text);
});

test("no name on any mapped city is taken as a question or a refusal, since a place named in full comes first",()=>{
  const folder=new URL("../../assets/cities/",import.meta.url),names=new Set();
  const gather=value=>{
    if(Array.isArray(value)){value.forEach(gather);return;}
    if(typeof value==="string"){if(/\p{L}{2}/u.test(value))names.add(value);return;}
    if(value&&typeof value==="object")Object.values(value).forEach(gather);
  };
  for(const file of readdirSync(folder).filter(name=>name.endsWith(".json.gz")))gather(JSON.parse(gunzipSync(readFileSync(new URL(file,folder)))));
  assert.ok(names.size>5000,"only "+names.size+" names");
  assert.deepEqual([...names].filter(name=>answeredFirst(name,words=>names.has(words))),[]);
  const wouldRefuse=[...names].filter(name=>answeredFirst(name,()=>false));
  for(const name of ["Not Out Of The Woods Yet","Why Not?","Can't Believe It's Not Meat"])assert.ok(wouldRefuse.includes(name),name);
});

const places=new URL("../../assets/places.json",import.meta.url);
test("no town of the gazetteer is read as an order, a question or a refusal",{skip:!existsSync(places)},()=>{
  const {cities,countries}=JSON.parse(readFileSync(places));
  for(const name of [...cities.flatMap(city=>[city[0],city[1]]),...Object.values(countries).map(([name])=>name)])for(const text of [name,"show me "+name,"D3 go to "+name])assert.equal(plainCommand(text),null,text);
});

test("the new phrases name no town, no world and no spot in downtown Chicago",{skip:!existsSync(places)},()=>{
  const towns=placeIndex(JSON.parse(readFileSync(places)));
  const chicago=cityLookup(cityArea(JSON.parse(gunzipSync(readFileSync(new URL("../../assets/cities/chicago-downtown.json.gz",import.meta.url)))),0));
  for(const text of ["head to the parcel","go to the package","fly to the box","go get the parcel","can you head to the parcel","take it to the drop-off","deliver it","come back","head home","hold on","carry on","go charge"]){
    assert.equal(towns(text),null,text);
    assert.equal(worldRequest(text),null,text);
    assert.equal(chicago.place(text,{x:0,z:0},null),null,text);
  }
});

test("every town, region, country and built-in world still reaches the world lookup, alone and in a plain request",{skip:!existsSync(places)},()=>{
  const {cities,countries,regions:areas}=JSON.parse(readFileSync(places)),none=()=>false;
  const names=new Set([...cities.flatMap(city=>[city[0],city[1],city[0]+", "+city[2].split(".")[0]]),...Object.values(countries).map(([name])=>name),...Object.values(areas),...Object.values(regions),"Lake Synevyr","real Ukraine","a large spider biome","container terminal"]);
  const blocked=[...names].flatMap(name=>[name,"show me "+name,"go to "+name,"take me to "+name,"please go to "+name,"I want to see "+name].filter(text=>!mayNameWorld(text,none)));
  assert.deepEqual(blocked,[]);
});

test("a place named in full may hold any word, and the same words not on the map may not",()=>{
  for(const name of ["Not Out Of The Woods Yet","Why Not Island","D4 Desert Diner","Are You River Cafe"]){
    assert.equal(mayNameWorld(name,words=>words===name),true,name);
    assert.equal(mayNameWorld(name,()=>false),false,name);
  }
});

test("wordings the rules were not written from: none about a vehicle, refused or asked reaches a world, and every plain one does",()=>{
  const none=()=>false;
  const kept=["I never said the forest","can't we skip the lake","drone eleven, back to the depot","please have rover 3 leave the village","D1 and D2 to the river","does anybody work at the factory?","where exactly is the canyon","you'd better not fly near the beach","is everyone out of the valley?","we don't need the warehouse any more","was that the island?","courier four should come to the office building","make them go to the lake","it isn't safe at the mountain","who's in the forest?","send all the rovers to the harbour","did it land on the beach","wouldn't the desert be too hot?","R3: factory"];
  const plain=["how about a big forest?","could I see the island please","show me the farmland","put me in a desert","an office with lots of storage","switch the scene to a valley","a village by the coast","let's try the canyon","create a suburb for me","would you please load the camp","new world: a shipping port","a factory floor with robots","please make it a mountain now"];
  for(const text of [...kept,...plain])assert.ok(worldRequest(text),text+" no longer names a world, so it proves nothing");
  assert.deepEqual(kept.filter(text=>mayNameWorld(text,none)),[]);
  assert.deepEqual(plain.filter(text=>!mayNameWorld(text,none)),[]);
});

test("San Francisco's Not Out Of The Woods Yet is found by its full name, and not by part of it in a refusal",()=>{
  const city=cityLookup(cityArea(JSON.parse(gunzipSync(readFileSync(new URL("../../assets/cities/san-francisco.json.gz",import.meta.url)))),0));
  const isPlace=words=>Boolean(city.place(words,{x:0,z:0},null)?.exact);
  for(const text of ["Not Out Of The Woods Yet","go to Not Out Of The Woods Yet"]){
    assert.equal(mayNameWorld(text,isPlace),true,text);
    assert.equal(answeredFirst(text,isPlace),null,text);
  }
  assert.equal(mayNameWorld("we are not out of the woods yet",isPlace),false);
});

import test from "node:test";
import assert from "node:assert/strict";
import {createVehicleVoice,voiceFor,toneFor,lineOf,PREFERENCE} from "../../scripts/vehicle_voice.js";

const voice=(name,localService=true,lang="en-US")=>({name,lang,localService});
const local=[voice("Daniel",true,"en-GB"),voice("Karen",true,"en-AU"),voice("Moira",true,"en-IE"),voice("Samantha")];

function setup({voices=local,saved=null,broken=false,synth}={}){
  const spoken=[],calls=[],stored=new Map(saved===null?[]:[[PREFERENCE,saved]]),timers=[];
  const speech=synth===undefined?{getVoices:()=>voices,cancel:()=>{calls.push("cancel");},speak:words=>{if(broken)throw Error("blocked");calls.push("speak");spoken.push(words);}}:synth;
  const attributes=new Map(),toggle=Object.assign(new EventTarget(),{title:"",setAttribute:(name,value)=>attributes.set(name,value)});
  const page=Object.assign(new EventTarget(),{hidden:false}),caption={textContent:""};
  const made=createVehicleVoice({synth:speech,utter:text=>({text}),caption,toggle,store:{get:key=>stored.get(key)??null,set:(key,value)=>stored.set(key,value)},page,wait:run=>timers.push(run),stop:()=>{}});
  return {made,spoken,calls,stored,timers,toggle,attributes,page,caption};
}
const said={by:"D3",kind:"drone",text:"I'm surveying."};

test("the line spoken is the line shown, and it names the vehicle in words",()=>{
  const s=setup();
  s.made.say(said);
  assert.equal(s.caption.textContent,"Drone 3: I'm surveying.");
  assert.equal(s.spoken[0].text,s.caption.textContent);
  assert.equal(lineOf({by:null,kind:"drone",text:"We're surveying."}),"Fleet: We're surveying.");
  s.timers.at(-1)();
  assert.equal(s.caption.textContent,"");
});

test("the newest reply replaces whatever was being said or waiting",()=>{
  const s=setup();
  s.made.say(said);s.made.say({...said,text:"I'm at 40 percent."});
  assert.deepEqual(s.calls,["cancel","speak","cancel","speak"]);
});

test("only voices on this machine are used, and with none the text is still shown",()=>{
  assert.equal(voiceFor([voice("Google US English",false)],"drone","D1"),null);
  assert.equal(voiceFor([{name:"Odd",lang:"en-US"}],"drone","D1"),null);
  const s=setup({voices:[voice("Google US English",false)]});
  s.made.say(said);
  assert.equal(s.spoken.length,0);
  assert.equal(s.caption.textContent,"Drone 3: I'm surveying.");
  assert.match(s.toggle.title,/No on-device voice/);
  const mixed=setup({voices:[voice("Google US English",false),voice("Samantha")]});
  mixed.made.say(said);
  assert.equal(mixed.spoken[0].voice.name,"Samantha");
});

test("drones and ground machines sound different, and each machine keeps its own sound",()=>{
  for(const id of ["1","2","3","4","5","6"]){
    const drone=voiceFor(local,"drone","D"+id),rover=voiceFor(local,"rover","R"+id);
    assert.notEqual(drone.name,rover.name);
    assert.equal(voiceFor(local.toReversed(),"drone","D"+id).name,drone.name);
    assert.ok(toneFor("drone","D"+id).pitch>toneFor("walker","W"+id).pitch&&toneFor("walker","W"+id).pitch>toneFor("rover","R"+id).pitch);
  }
  assert.notDeepEqual(toneFor("drone","D1"),toneFor("drone","D2"));
  assert.equal(voiceFor([voice("Samantha")],"rover","R1").name,"Samantha");
});

const mac=["Daniel (English (United Kingdom))","Eddy (English (US))","Flo (English (US))","Fred","Grandma (English (US))","Grandpa (English (UK))","Karen","Moira","Reed (English (US))","Rishi","Rocko (English (US))","Samantha","Sandy (English (US))","Shelley (English (US))"].map(name=>voice(name));
const chosen=voices=>new Set(["drone","rover","walker"].flatMap(kind=>["1","2","3","4","5","6","7","8"].map(id=>voiceFor(voices,kind,id).name)));

test("the robotic system voices are used only when nothing better is installed",()=>{
  const robotic=/^(?:Eddy|Flo|Fred|Grandma|Grandpa|Reed|Rocko|Sandy|Shelley)/;
  assert.deepEqual([...chosen(mac)].filter(name=>robotic.test(name)),[]);
  assert.ok(chosen(mac).size>=4);
  assert.equal(voiceFor([voice("Rocko (English (US))")],"drone","D1").name,"Rocko (English (US))");
});

test("a downloaded high-quality voice is preferred over the standard ones",()=>{
  assert.deepEqual([...chosen([...mac,voice("Ava (Premium)"),voice("Zoe (Enhanced)")])].toSorted(),["Ava (Premium)","Zoe (Enhanced)"]);
});

test("one downloaded voice joins the standard ones, so drones and ground machines still differ",()=>{
  const voices=[...mac,voice("Ava (Premium)")],names=chosen(voices);
  assert.ok(names.has("Ava (Premium)")&&names.size>=4);
  for(const id of ["1","2","3","4"])assert.notEqual(voiceFor(voices,"drone",id).name,voiceFor(voices,"rover",id).name);
});

test("English comes before quality, and another language is used when it is all there is",()=>{
  assert.equal(voiceFor([voice("Amelie (Premium)",true,"fr-CA"),voice("Samantha")],"drone","D1").name,"Samantha");
  assert.equal(voiceFor([voice("Thomas",true,"fr-FR")],"drone","D1").name,"Thomas");
});

test("no voice is bent far from how it was recorded",()=>{
  for(const kind of ["drone","rover","walker"])for(const id of ["1","2","3","4"]){
    const {pitch,rate}=toneFor(kind,id);
    assert.ok(Math.abs(pitch-1)<=.06&&rate===1,kind+id+" "+pitch+" "+rate);
  }
});

test("the switch silences the voices at once, keeps the text and is remembered",()=>{
  const s=setup();
  assert.equal(s.attributes.get("aria-pressed"),"true");
  s.toggle.dispatchEvent(new Event("click"));
  assert.equal(s.calls.at(-1),"cancel");
  assert.equal(s.attributes.get("aria-pressed"),"false");
  s.made.say(said);
  assert.equal(s.spoken.length,0);
  assert.equal(s.caption.textContent,"Drone 3: I'm surveying.");
  assert.equal(s.stored.get(PREFERENCE),"off");
  const later=setup({saved:"off"});
  later.made.say(said);
  assert.equal(later.spoken.length,0);
});

test("nothing is said while the microphone listens or the page is hidden",()=>{
  const s=setup();
  s.made.say(said);
  s.made.microphone(true);
  assert.equal(s.calls.at(-1),"cancel");
  s.made.say(said);
  assert.equal(s.spoken.length,1);
  s.made.microphone(false);
  s.made.say(said);
  assert.equal(s.spoken.length,2);
  s.page.hidden=true;s.page.dispatchEvent(new Event("visibilitychange"));
  assert.equal(s.calls.at(-1),"cancel");
  s.made.say(said);
  assert.equal(s.spoken.length,2);
});

test("a browser without speech, or one that refuses to speak, only loses the sound",()=>{
  const missing=setup({synth:null});
  missing.made.say(said);
  assert.equal(missing.caption.textContent,"Drone 3: I'm surveying.");
  assert.match(missing.toggle.title,/cannot speak/);
  const throwing={getVoices(){throw Error("no");},cancel(){throw Error("no");},speak(){throw Error("no");},addEventListener(){throw Error("no");}};
  for(const s of [setup({broken:true}),setup({synth:throwing})]){
    assert.doesNotThrow(()=>{s.made.say(said);s.made.hush();s.made.microphone(true);});
    assert.equal(s.caption.textContent,"Drone 3: I'm surveying.");
  }
});

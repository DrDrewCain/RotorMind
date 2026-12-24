// @ts-check
import {spokenId} from "./vehicle_replies.js";

/** @typedef {{by:string|null,kind:string,text:string,shown?:boolean}} Said */
/** @typedef {{name:string,lang:string,localService:boolean}} VoiceLike */
/** @typedef {{getVoices:()=>SpeechSynthesisVoice[],speak:(utterance:SpeechSynthesisUtterance)=>void,cancel:()=>void,addEventListener?:(type:"voiceschanged",listener:()=>void)=>void}} Synth */
/** @typedef {{get:(key:string)=>string|null,set:(key:string,value:string)=>void}} Store */

export const PREFERENCE="minimac.vehicle.voices";
const NOVELTY=/^(?:albert|bad news|bahh|bells|boing|bubbles|cellos|fred|good news|jester|junior|kathy|organ|ralph|superstar|trinoids|whisper|wobble|zarvox)\b/i;
const ROBOTIC=/^(?:eddy|flo|grandma|grandpa|reed|rocko|sandy|shelley)\b/i,REFINED=/\((?:premium|enhanced)\)/i;

/** @param {string|null} id */
const numberOf=id=>Number(id?.match(/\d+/)?.[0]??0);

/** @template {VoiceLike} V @param {readonly V[]} voices @returns {readonly V[]} */
function mostNatural(voices){
  const refined=voices.filter(voice=>REFINED.test(voice.name));
  if(refined.length>1)return refined;
  const natural=voices.filter(voice=>!ROBOTIC.test(voice.name));
  return natural.length?natural:voices;
}

/** @template {VoiceLike} V @param {readonly V[]} voices @param {string} kind @param {string|null} id @returns {V|null} */
export function voiceFor(voices,kind,id){
  const local=voices.filter(voice=>voice.localService===true&&!NOVELTY.test(voice.name)),english=local.filter(voice=>/^en\b/i.test(voice.lang));
  const pool=mostNatural(english.length?english:local).toSorted((a,b)=>a.name.localeCompare(b.name)||a.lang.localeCompare(b.lang));
  if(!pool.length)return null;
  const side=pool.filter((_,i)=>i%2===(kind==="drone"?0:1)),own=side.length?side:pool;
  return own[numberOf(id)%own.length];
}

/** @param {string} kind @param {string|null} id */
export function toneFor(kind,id){
  const step=numberOf(id)%4*.01;
  if(kind==="drone")return {pitch:1.02+step,rate:1};
  return {pitch:(kind==="rover"?.95:.98)+step,rate:1};
}

/** @param {Said} said */
export const lineOf=({by,text})=>spokenId(by)+": "+text;

/**
 * @param {{synth:Synth|null,utter:(text:string)=>SpeechSynthesisUtterance,caption:HTMLElement,toggle:HTMLButtonElement,store:Store,
 *   page:Pick<Document,"hidden"|"addEventListener">,wait?:(run:()=>void,ms:number)=>number,stop?:(timer:number)=>void}} options
 */
export function createVehicleVoice({synth,utter,caption,toggle,store,page,wait=(run,ms)=>window.setTimeout(run,ms),stop=timer=>window.clearTimeout(timer)}){
  let enabled=store.get(PREFERENCE)!=="off",listening=false,timer=0;
  /** @type {SpeechSynthesisUtterance|null} */
  let speaking=null;

  function voices(){
    try{return synth?.getVoices()??[];}
    catch{return [];}
  }
  function hush(){
    speaking=null;
    try{synth?.cancel();}catch{}
  }
  function show(){
    const able=voiceFor(voices(),"drone",null)!==null;
    toggle.setAttribute("aria-pressed",String(enabled));
    toggle.title=!synth?"This browser cannot speak · Replies are shown as text":!able?"No on-device voice found · Replies are shown as text":"Vehicle voices · "+(enabled?"On":"Off");
  }
  /** @param {string} line */
  function write(line){
    stop(timer);
    caption.textContent=line;
    timer=wait(()=>{caption.textContent="";},5000+60*line.length);
  }
  /** @param {string} line @param {Said} said */
  function speak(line,{by,kind}){
    hush();
    if(!synth||!enabled||listening||page.hidden)return;
    try{
      const voice=voiceFor(voices(),kind,by);
      if(!voice)return;
      const words=utter(line);
      words.voice=voice;words.lang=voice.lang;
      Object.assign(words,toneFor(kind,by));
      speaking=words;
      words.onend=()=>{if(speaking===words)speaking=null;};
      synth.speak(words);
    }catch{speaking=null;}
  }
  toggle.addEventListener("click",()=>{
    enabled=!enabled;
    store.set(PREFERENCE,enabled?"on":"off");
    if(!enabled)hush();
    show();
  });
  page.addEventListener("visibilitychange",()=>{if(page.hidden)hush();});
  try{synth?.addEventListener?.("voiceschanged",show);}catch{}
  show();
  return {
    /** @param {Said} said */
    say(said){
      const line=lineOf(said);
      if(said.shown!==false)write(line);
      speak(line,said);
    },
    hush,
    /** @param {boolean} on */
    microphone(on){
      listening=on;
      if(on)hush();
    }
  };
}

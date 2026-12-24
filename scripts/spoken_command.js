// @ts-check
import {commandStates} from "./audio_intents.js";
import {loadAudioInput} from "./audio_encoder.js";

/** @typedef {EventTarget & {readonly allowed:boolean}} MicSwitch */
/** @typedef {import("./core_voice.js").WholeCore & {hidden:(texts:string[])=>Promise<import("./fleet_inference.js").Hidden|import("./fleet_inference.js").Refused|null>}} Core */
/** @typedef {{command:string|null}|null} Heard */
/** @typedef {(core:Core,sha:string)=>Promise<(wave:Float32Array)=>Heard|Promise<Heard>>} Prepare */
/** @param {Core} core @param {string} sha */
export async function prepare(core,sha){
  const states=await commandStates(async texts=>{
    const result=await core.hidden(texts);
    if(!result||!("hidden" in result))throw Error("ToroMind is still loading");
    return result.hidden;
  });
  return loadAudioInput(sha,states);
}

/**
 * @param {Core} core @param {string} sha @param {HTMLButtonElement} button
 * @param {HTMLInputElement} field @param {HTMLElement} notice @param {HTMLButtonElement} toggle
 * @param {Prepare} [prepareInput] @param {(on:boolean)=>void} [onListening]
 */
export function spokenCommand(core,sha,button,field,notice,toggle,prepareInput=prepare,onListening=()=>{}){
  if(!navigator.mediaDevices?.getUserMedia||!window.AudioWorkletNode)return;
  // A local kiosk may install this read-only bridge before the page starts.
  // Its physical switch can block voice, but can never initiate recording.
  const interlock=/** @type {Window & {toroMindMicSwitch?:MicSwitch}} */(window).toroMindMicSwitch;
  function permitted(){
    try{return interlock===undefined||interlock.allowed===true;}
    catch{return false;}
  }
  const wave=new Float32Array(80000);
  let used=0,session=0,timer=0,enabled=false,thinking=false,draft="";
  /** @type {AudioContext|undefined} */
  let context;
  /** @type {MediaStream|undefined} */
  let stream;
  /** @type {Awaited<ReturnType<Prepare>>|undefined} */
  let encode;
  /** @param {string} text */
  const show=text=>{notice.textContent=text;notice.hidden=!text;};
  function release(){
    session++;clearTimeout(timer);
    stream?.getTracks().forEach(t=>t.stop());stream=undefined;
    if(context)void context.close();context=undefined;
    button.setAttribute("aria-pressed","false");
    button.title="Speak a command";button.disabled=false;
    onListening(false);
  }
  function cancel(){
    if(thinking){session++;thinking=false;show("");}
    if(!context)return;
    release();used=0;wave.fill(0);show("");
  }
  /** @param {Float32Array} clip */
  function answerTo(clip){
    try{return encode?.(clip);}finally{clip.fill(0);}
  }
  async function finish(){
    if(!permitted()||!stream||stream.getAudioTracks().some(t=>t.muted||t.readyState!=="live")){
      setEnabled(false);return;
    }
    release();
    const token=session,size=used;
    used=0;
    const wanted=()=>token===session&&enabled&&!field.disabled&&!field.value;
    if(!wanted()){wave.fill(0);show("");return;}
    const clip=wave.slice(0,size);
    wave.fill(0);
    thinking=true;
    show("Working out what you said…");
    try{
      const result=await answerTo(clip);
      if(!wanted())return;
      if(!result?.command){show("Unclear command. Try “Fly home” or “Find the red parcel”.");return;}
      field.value=draft=result.command;
      field.focus();
      show("Check the command, then press Send.");
    }catch{
      if(token!==session)return;
      setEnabled(false);
      show("Voice unavailable. Type a command instead.");
    }finally{
      if(token===session)thinking=false;
    }
  }
  function setEnabled(/** @type {boolean} */ value){
    const blocked=!permitted();
    toggle.disabled=blocked;
    if(blocked)value=false;
    enabled=value;
    toggle.setAttribute("aria-checked",String(value));
    toggle.textContent="Voice commands · "+(blocked?"Device muted":value?"On":"Off");
    if(!value){
      cancel();
      if(draft&&field.value===draft){field.value="";show("");}
      draft="";
      encode=undefined;
    }
    button.hidden=!value;
    button.disabled=!value;
  }
  setEnabled(false);
  interlock?.addEventListener("change",()=>{
    if(!enabled||!permitted())setEnabled(false);
  });
  toggle.onclick=()=>setEnabled(!enabled);
  if(toggle.parentElement)toggle.parentElement.hidden=false;
  button.onclick=async()=>{
    if(!permitted()){setEnabled(false);return;}
    if(!enabled||button.disabled)return;
    if(stream){finish();return;}
    if(field.disabled||field.value){show("Clear the current command before speaking.");return;}
    if(core.status().state!=="ready"){show("ToroMind is still loading.");return;}
    cancel();
    button.disabled=true;
    const token=++session;
    try{
      const ctx=new AudioContext({sampleRate:16000});
      context=ctx;
      onListening(true);
      show("Preparing ToroMind’s audio input…");
      await ctx.resume();
      await ctx.audioWorklet.addModule("/command_mic.js");
      if(token!==session)return;
      const prepared=encode??await prepareInput(core,sha);
      if(token!==session)return;
      if(!permitted()){setEnabled(false);return;}
      encode=prepared;
      if(ctx.sampleRate!==16000)throw Error("Unsupported sample rate");
      show("Allow microphone access to speak.");
      const media=await navigator.mediaDevices.getUserMedia({audio:{channelCount:1,noiseSuppression:false,echoCancellation:true}});
      if(token!==session){media.getTracks().forEach(t=>t.stop());return;}
      stream=media;
      const revoke=()=>{if(token===session)setEnabled(false);};
      const tracks=media.getAudioTracks();
      if(!permitted()||!tracks.length||tracks.some(t=>t.muted||t.readyState!=="live")){revoke();return;}
      for(const track of tracks){
        track.addEventListener("ended",revoke,{once:true});
        track.addEventListener("mute",revoke,{once:true});
      }
      const mic=new AudioWorkletNode(ctx,"command-mic",{numberOfOutputs:0});
      mic.port.onmessage=({data})=>{
        if(token!==session||!(data instanceof Float32Array))return;
        const block=data.subarray(0,wave.length-used);
        wave.set(block,used);used+=block.length;
        if(used===wave.length)finish();
      };
      ctx.createMediaStreamSource(media).connect(mic);
      button.disabled=false;button.title="Finish speaking";button.setAttribute("aria-pressed","true");
      show("Listening · Tap the mic to finish or Esc to cancel.");
      timer=window.setTimeout(finish,5000);
    }catch{
      if(session===token){
        setEnabled(false);
        show("Voice unavailable. Check microphone access or type a command.");
      }
    }
  };
  field.addEventListener("input",()=>{draft="";cancel();});
  // A local hardware bridge can revoke access. Only the user switch enables it.
  window.addEventListener("toromind:mute",()=>setEnabled(false));
  window.addEventListener("pagehide",()=>setEnabled(false));
  window.addEventListener("keydown",e=>{if(e.key==="Escape"&&(context||draft||thinking))setEnabled(false);});
  document.addEventListener("visibilitychange",()=>{if(document.hidden)setEnabled(false);});
  return ()=>{draft="";cancel();};
}

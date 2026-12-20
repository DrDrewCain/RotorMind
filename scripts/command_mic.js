// Mono 16 kHz. Recording is opt-in, capped at five seconds in the worklet
// even when the renderer is busy, and never connected to audible output.
class CommandMic extends AudioWorkletProcessor {
  constructor(){
    super();
    this.remaining=80000;
  }
  process(inputs){
    const input=inputs[0]?.[0];
    if(input&&this.remaining>0){
      // Resampling and automatic gain can overshoot digital full scale.
      const samples=input.subarray(0,this.remaining).map(x=>Math.max(-1,Math.min(1,x)));
      this.remaining-=samples.length;
      this.port.postMessage(samples,[samples.buffer]);
    }
    return this.remaining>0;
  }
}
registerProcessor("command-mic",CommandMic);

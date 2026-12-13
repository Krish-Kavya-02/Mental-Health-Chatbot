/* No network or storage. Mono downsampling and 20 ms PCM16 transfer only. */
class MindMatePCM extends AudioWorkletProcessor {
  constructor() { super(); this.phase=0; this.sum=0; this.count=0; this.frame=new Int16Array(320); this.index=0; this.energy=0; }
  process(inputs,outputs) {
    const channels=inputs[0];
    const input=channels?.[0];
    for(const output of outputs) for(const channel of output) channel.fill(0);
    if(!input) return true;
    for(let i=0;i<input.length;i++) {
      let mono=0;
      for(const channel of channels)mono+=channel[i]||0;
      this.sum+=mono/channels.length; this.count++; this.phase+=16000/sampleRate;
      if(this.phase>=1) {
        this.phase-=1;
        const sample=Math.max(-1,Math.min(1,this.sum/this.count));
        this.sum=0; this.count=0;
        this.frame[this.index++]=Math.round(sample*(sample<0?32768:32767));
        this.energy+=sample*sample;
        if(this.index===320) {
          this.port.postMessage({pcm:this.frame.buffer,rms:Math.sqrt(this.energy/320),capturedAt:currentTime},[this.frame.buffer]);
          this.frame=new Int16Array(320); this.index=0; this.energy=0;
        }
      }
    }
    return true;
  }
}
registerProcessor('mindmate-pcm',MindMatePCM);

/* Capture mono PCM16 on the audio rendering thread. */
class SpeechCapture extends AudioWorkletProcessor {
  constructor() {
    super();
    this.bytes = new ArrayBuffer(1280);
    this.buffer = new DataView(this.bytes);
    this.offset = 0;
  }

  process(inputs) {
    const samples = inputs[0][0];
    if (!samples) return true;
    for (const value of samples) {
      this.buffer.setInt16(this.offset, Math.max(-1, Math.min(1, value)) * 32767, true);
      this.offset += 2;
      if (this.offset === this.bytes.byteLength) {
        this.port.postMessage(this.bytes, [this.bytes]);
        this.bytes = new ArrayBuffer(1280);
        this.buffer = new DataView(this.bytes);
        this.offset = 0;
      }
    }
    return true;
  }
}

registerProcessor("speech-capture", SpeechCapture);

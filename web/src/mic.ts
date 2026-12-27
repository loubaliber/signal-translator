// Microphone capture. The browser's call-audio processing (echo cancellation,
// noise suppression, automatic gain) is tuned for voices and can erase tones
// and everyday sounds, so it is turned off.
import { resample } from './resample.ts';
import { YAMNET_SAMPLE_RATE } from './yamnet.ts';

export interface Recording {
  /** Stops early; resolves with 16 kHz mono audio. */
  stop(): Promise<Float32Array>;
  /** Resolves when recording ends, by stop() or the time limit. */
  done: Promise<Float32Array>;
}

export async function record(maxSeconds: number, onLevel?: (rms: number) => void): Promise<Recording> {
  const stream = await navigator.mediaDevices.getUserMedia({
    audio: { echoCancellation: false, noiseSuppression: false, autoGainControl: false, channelCount: 1 },
  });
  const context = new AudioContext();
  const source = context.createMediaStreamSource(stream);
  // ScriptProcessorNode is deprecated but works in every browser without a
  // separate worklet file, and gives raw samples (no lossy codec).
  const processor = context.createScriptProcessor(4096, 1, 1);
  const chunks: Float32Array[] = [];
  const maxSamples = maxSeconds * context.sampleRate;
  let total = 0;

  let finish!: () => void;
  const done = new Promise<Float32Array>((resolve) => {
    let finished = false;
    finish = () => {
      if (finished) return;
      finished = true;
      processor.disconnect();
      source.disconnect();
      stream.getTracks().forEach((t) => t.stop());
      const all = new Float32Array(total);
      let offset = 0;
      for (const c of chunks) all.set(c, offset), (offset += c.length);
      const rate = context.sampleRate;
      void context.close();
      resolve(resample(all, rate, YAMNET_SAMPLE_RATE));
    };
  });

  processor.onaudioprocess = (event) => {
    const input = event.inputBuffer.getChannelData(0);
    chunks.push(input.slice());
    total += input.length;
    if (onLevel) {
      let sum = 0;
      for (const x of input) sum += x * x;
      onLevel(Math.sqrt(sum / input.length));
    }
    if (total >= maxSamples) finish();
  };
  source.connect(processor);
  processor.connect(context.destination);

  return {
    stop: () => {
      finish();
      return done;
    },
    done,
  };
}

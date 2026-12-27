// Browser-only audio decoding: any format the browser can decode, downmixed to
// mono and resampled to the rate YAMNet expects.
import { YAMNET_SAMPLE_RATE } from './yamnet.ts';

export async function decodeToMono16k(data: ArrayBuffer): Promise<Float32Array> {
  // decodeAudioData resamples to its context's rate, so decode straight to
  // 16 kHz. Decoding at another rate and rendering down again resamples twice.
  const decoded = await new OfflineAudioContext(1, 1, YAMNET_SAMPLE_RATE).decodeAudioData(data);
  if (decoded.numberOfChannels === 1) return decoded.getChannelData(0).slice();

  // Downmix to mono by averaging channels.
  const mono = new Float32Array(decoded.length);
  for (let c = 0; c < decoded.numberOfChannels; c++) {
    const channel = decoded.getChannelData(c);
    for (let i = 0; i < mono.length; i++) mono[i] += channel[i] / decoded.numberOfChannels;
  }
  return mono;
}

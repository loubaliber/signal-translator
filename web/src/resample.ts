// Windowed-sinc resampler, shared by the app (mic audio) and the Node
// evaluation (dataset WAVs), so both feed YAMNet the same samples.

const HALF_TAPS = 16; // zero crossings on each side of the kernel center
const KAISER_BETA = 8.6;

/** Zeroth-order modified Bessel function, for the Kaiser window. */
function bessel0(x: number): number {
  let sum = 1;
  let term = 1;
  const q = (x * x) / 4;
  for (let k = 1; k < 50; k++) {
    term *= q / (k * k);
    sum += term;
    if (term < 1e-12 * sum) break;
  }
  return sum;
}

const KAISER_NORM = bessel0(KAISER_BETA);

function kaiser(x: number): number {
  // x in [-1, 1]
  return bessel0(KAISER_BETA * Math.sqrt(Math.max(0, 1 - x * x))) / KAISER_NORM;
}

export function resample(input: Float32Array, fromRate: number, toRate: number): Float32Array {
  if (fromRate === toRate) return input.slice();
  const ratio = toRate / fromRate;
  // Low-pass below the lower Nyquist frequency to avoid aliasing when downsampling.
  const cutoff = Math.min(1, ratio) * 0.97;
  const span = HALF_TAPS / cutoff; // kernel half-width in input samples
  const out = new Float32Array(Math.floor(input.length * ratio));
  for (let n = 0; n < out.length; n++) {
    const center = n / ratio;
    const lo = Math.max(0, Math.ceil(center - span));
    const hi = Math.min(input.length - 1, Math.floor(center + span));
    let acc = 0;
    let weight = 0;
    for (let i = lo; i <= hi; i++) {
      const d = i - center;
      const x = d * cutoff;
      const sinc = x === 0 ? 1 : Math.sin(Math.PI * x) / (Math.PI * x);
      const w = cutoff * sinc * kaiser(d / span);
      acc += input[i] * w;
      weight += w;
    }
    // Normalizing by the summed weight keeps DC gain at 1, including near the edges.
    out[n] = weight !== 0 ? acc / weight : 0;
  }
  return out;
}

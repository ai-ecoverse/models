export const CONFIG = {
  historyRows: 60,
  controlHz: 30,
  actionOffset: 2,
  chunkRows: 4,
  inputFrameStrideMs: 200,
  clickHoldMs: 50,
  foveaCropPx: 224,
  foveaRenderPx: 672,
  factor: 32,
  patch: 16,
  merge: 2,
  temporal: 2,
  minPixels: 65536,
  maxPixels: 518400,
  pixelMeanXY: [650.0169387569567, 382.25309131441554],
  pixelScalePx: 296.3851072094528,
  visionStartId: 248053,
  visionEndId: 248054,
  headTokens: 4,
  textSlots: 256,
  positionSide: 48,
  visionHeadDim: 64,
  hidden: 1024,
  completeThreshold: 0.9,
  impossibleThreshold: 0.9,
};

export const SEGMENT = { TEXT: 0, STATE: 1, FOVEA: 2, HEAD: 4, FRAME: 5 };
export const GESTURES = ['move', 'hold', 'click', 'double_click', 'right_click', 'scroll_up', 'scroll_down'];
export const STATUSES = ['in_progress', 'complete', 'impossible'];

const f32 = Math.fround;

export function roundHalfEven(x) {
  const r = Math.round(x);
  if (Math.abs(x % 1) === 0.5 && r % 2 !== 0) return r - 1;
  return r;
}

export function smartResize(height, width, c = CONFIG) {
  const { factor, minPixels, maxPixels } = c;
  let hBar = roundHalfEven(height / factor) * factor;
  let wBar = roundHalfEven(width / factor) * factor;
  if (hBar * wBar > maxPixels) {
    const beta = Math.sqrt((height * width) / maxPixels);
    hBar = Math.max(factor, Math.floor(height / beta / factor) * factor);
    wBar = Math.max(factor, Math.floor(width / beta / factor) * factor);
  } else if (hBar * wBar < minPixels) {
    const beta = Math.sqrt(minPixels / (height * width));
    hBar = Math.ceil((height * beta) / factor) * factor;
    wBar = Math.ceil((width * beta) / factor) * factor;
  }
  return [hBar, wBar];
}

function aaCoefficients(inSize, outSize) {
  const scale = inSize / outSize;
  const filterScale = Math.max(scale, 1);
  const support = filterScale;
  const ss = 1 / filterScale;
  const starts = new Int32Array(outSize);
  const counts = new Int32Array(outSize);
  const width = Math.ceil(support) * 2 + 1;
  const weights = new Float64Array(outSize * width);
  for (let i = 0; i < outSize; i++) {
    const center = (i + 0.5) * scale;
    const xmin = Math.max(Math.trunc(center - support + 0.5), 0);
    const xmax = Math.min(Math.trunc(center + support + 0.5), inSize) - xmin;
    let total = 0;
    for (let j = 0; j < xmax; j++) {
      const w = Math.max(0, 1 - Math.abs((j + xmin - center + 0.5) * ss));
      weights[i * width + j] = w;
      total += w;
    }
    for (let j = 0; j < xmax; j++) weights[i * width + j] = total ? weights[i * width + j] / total : 0;
    starts[i] = xmin;
    counts[i] = xmax;
  }
  return { starts, counts, weights, width };
}

const clampByte = (v) => (v < 0 ? 0 : v > 255 ? 255 : Math.round(v));

export function resizeRGB(src, sw, sh, dw, dh) {
  if (sw === dw && sh === dh) return src;
  const h = aaCoefficients(sw, dw);
  const tmp = new Uint8Array(dw * sh * 3);
  for (let y = 0; y < sh; y++) {
    const row = y * sw * 3;
    for (let x = 0; x < dw; x++) {
      const s = h.starts[x];
      const n = h.counts[x];
      let r = 0, g = 0, b = 0;
      for (let k = 0; k < n; k++) {
        const w = h.weights[x * h.width + k];
        const p = row + (s + k) * 3;
        r += src[p] * w;
        g += src[p + 1] * w;
        b += src[p + 2] * w;
      }
      const o = (y * dw + x) * 3;
      tmp[o] = clampByte(r);
      tmp[o + 1] = clampByte(g);
      tmp[o + 2] = clampByte(b);
    }
  }
  const v = aaCoefficients(sh, dh);
  const out = new Uint8Array(dw * dh * 3);
  for (let y = 0; y < dh; y++) {
    const s = v.starts[y];
    const n = v.counts[y];
    for (let x = 0; x < dw; x++) {
      let r = 0, g = 0, b = 0;
      for (let k = 0; k < n; k++) {
        const w = v.weights[y * v.width + k];
        const p = ((s + k) * dw + x) * 3;
        r += tmp[p] * w;
        g += tmp[p + 1] * w;
        b += tmp[p + 2] * w;
      }
      const o = (y * dw + x) * 3;
      out[o] = clampByte(r);
      out[o + 1] = clampByte(g);
      out[o + 2] = clampByte(b);
    }
  }
  return out;
}

export function rgbaToRgb(rgba, w, h) {
  const out = new Uint8Array(w * h * 3);
  for (let i = 0, j = 0; i < w * h; i++, j += 4) {
    out[i * 3] = rgba[j];
    out[i * 3 + 1] = rgba[j + 1];
    out[i * 3 + 2] = rgba[j + 2];
  }
  return out;
}

export function foveaOrigin(w, h, cursor, window) {
  const scale = [f32(w), f32(h)];
  const center = [roundHalfEven(f32(f32(cursor[0]) * scale[0])), roundHalfEven(f32(f32(cursor[1]) * scale[1]))];
  const slack = [w - window, h - window];
  const origin = [0, 1].map((i) => Math.min(Math.max(center[i] - (window >> 1), Math.min(slack[i], 0)), Math.max(slack[i], 0)));
  const box = [f32(origin[0] / scale[0]), f32(origin[1] / scale[1]), f32(window / scale[0]), f32(window / scale[1])];
  return { origin, box };
}

const matrixCache = new Map();

export function resizeMatrix(src, dst, transpose) {
  const key = `${src}:${dst}:${transpose ? 1 : 0}`;
  if (matrixCache.has(key)) return matrixCache.get(key);
  const c = aaCoefficients(src, dst);
  const m = new Float32Array(src * dst);
  for (let i = 0; i < dst; i++) {
    for (let k = 0; k < c.counts[i]; k++) {
      const j = c.starts[i] + k;
      const v = c.weights[i * c.width + k];
      if (transpose) m[j * dst + i] = v;
      else m[i * src + j] = v;
    }
  }
  matrixCache.set(key, m);
  return m;
}

export function cropClamped(frame, w, h, cursor, window) {
  const scale = [f32(w), f32(h)];
  const center = [roundHalfEven(f32(f32(cursor[0]) * scale[0])), roundHalfEven(f32(f32(cursor[1]) * scale[1]))];
  const slack = [w - window, h - window];
  const origin = [0, 1].map((i) => Math.min(Math.max(center[i] - (window >> 1), Math.min(slack[i], 0)), Math.max(slack[i], 0)));
  const box = [f32(origin[0] / scale[0]), f32(origin[1] / scale[1]), f32(window / scale[0]), f32(window / scale[1])];
  const crop = new Uint8Array(window * window * 3);
  for (let y = 0; y < window; y++) {
    const sy = origin[1] + y;
    if (sy < 0 || sy >= h) continue;
    for (let x = 0; x < window; x++) {
      const sx = origin[0] + x;
      if (sx < 0 || sx >= w) continue;
      const s = (sy * w + sx) * 3;
      const d = (y * window + x) * 3;
      crop[d] = frame[s];
      crop[d + 1] = frame[s + 1];
      crop[d + 2] = frame[s + 2];
    }
  }
  return { crop, box };
}

export function patchify(frames, w, h, out, c = CONFIG) {
  const { patch: p, merge: m, temporal: t } = c;
  const gh = h / p;
  const gw = w / p;
  const dim = 3 * t * p * p;
  const data = out || new Float32Array(gh * gw * dim);
  let row = 0;
  for (let bh = 0; bh < gh / m; bh++) {
    for (let bw = 0; bw < gw / m; bw++) {
      for (let m1 = 0; m1 < m; m1++) {
        for (let m2 = 0; m2 < m; m2++) {
          const y0 = (bh * m + m1) * p;
          const x0 = (bw * m + m2) * p;
          let o = row * dim;
          for (let ch = 0; ch < 3; ch++) {
            for (let ti = 0; ti < t; ti++) {
              const src = frames[Math.min(ti, frames.length - 1)];
              for (let p1 = 0; p1 < p; p1++) {
                let s = ((y0 + p1) * w + x0) * 3 + ch;
                for (let p2 = 0; p2 < p; p2++, s += 3) data[o++] = src[s] / 127.5 - 1;
              }
            }
          }
          row++;
        }
      }
    }
  }
  return { data, grid: [gh, gw], count: gh * gw, dim };
}

function linspace(start, end, steps) {
  const out = new Float64Array(steps);
  if (steps === 1) {
    out[0] = start;
    return out;
  }
  const step = f32((end - start) / (steps - 1));
  const half = Math.floor(steps / 2);
  for (let i = 0; i < steps; i++) out[i] = i < half ? f32(start + step * i) : f32(end - step * (steps - 1 - i));
  return out;
}

function mergeOrder(gh, gw, m = CONFIG.merge) {
  const order = new Int32Array(gh * gw);
  let k = 0;
  for (let bh = 0; bh < gh / m; bh++)
    for (let bw = 0; bw < gw / m; bw++)
      for (let m1 = 0; m1 < m; m1++) for (let m2 = 0; m2 < m; m2++) order[k++] = (bh * m + m1) * gw + bw * m + m2;
  return order;
}

const tableCache = new Map();

export function visionTables(gh, gw, c = CONFIG) {
  const key = `${gh}x${gw}`;
  if (tableCache.has(key)) return tableCache.get(key);
  const side = c.positionSide;
  const rows = linspace(0, side - 1, gh);
  const cols = linspace(0, side - 1, gw);
  const n = gh * gw;
  const order = mergeOrder(gh, gw);
  const posIndex = new BigInt64Array(4 * n);
  const posWeight = new Float32Array(4 * n);
  const half = c.visionHeadDim / 2;
  const inv = [];
  for (let i = 0; i < half; i += 2) inv.push(f32(1 / f32(Math.pow(10000, f32(i / half)))));
  const nf = inv.length;
  const cos = new Float32Array(n * c.visionHeadDim);
  const sin = new Float32Array(n * c.visionHeadDim);
  for (let k = 0; k < n; k++) {
    const src = order[k];
    const r = Math.floor(src / gw);
    const col = src % gw;
    const rf = Math.trunc(rows[r]);
    const cf = Math.trunc(cols[col]);
    const rc = Math.min(rf + 1, side - 1);
    const cc = Math.min(cf + 1, side - 1);
    const dh = f32(rows[r] - rf);
    const dw = f32(cols[col] - cf);
    posIndex[k] = BigInt(rf * side + cf);
    posIndex[n + k] = BigInt(rf * side + cc);
    posIndex[2 * n + k] = BigInt(rc * side + cf);
    posIndex[3 * n + k] = BigInt(rc * side + cc);
    posWeight[k] = f32(f32(1 - dh) * f32(1 - dw));
    posWeight[n + k] = f32(f32(1 - dh) * dw);
    posWeight[2 * n + k] = f32(dh * f32(1 - dw));
    posWeight[3 * n + k] = f32(dh * dw);
    const o = k * c.visionHeadDim;
    for (let j = 0; j < nf; j++) {
      const a = f32(r * inv[j]);
      const b = f32(col * inv[j]);
      for (const base of [0, half]) {
        cos[o + base + j] = Math.cos(a);
        sin[o + base + j] = Math.sin(a);
        cos[o + base + nf + j] = Math.cos(b);
        sin[o + base + nf + j] = Math.sin(b);
      }
    }
  }
  const result = { posIndex, posWeight, cos, sin, count: n };
  tableCache.set(key, result);
  return result;
}

export function formatTimestamp(seconds) {
  return `<${seconds.toFixed(2)} seconds>`;
}

export function rebasedTimes(times) {
  const ts = times.map((t) => f32(t));
  const last = ts[ts.length - 1];
  const dt = ts.map((t) => f32(t - last));
  return dt.map((d) => f32(d - dt[0]));
}

export function formatTaskPrompt(task, device, width, height) {
  const baked = /^Device: (\S+)\. /.exec(task);
  let instruction = task;
  let dev = device;
  if (baked) {
    instruction = task.slice(baked[0].length);
    if (dev == null) dev = baked[1];
  }
  const prefix = dev ? `Device: ${dev}. ` : '';
  return `${prefix}Screen: ${width}x${height}. Task: ${instruction}`;
}

function patchUnder(point, grid) {
  const [rows, columns] = grid;
  const cx = Math.min(Math.floor(f32(Math.min(Math.max(point[0], 0), 1) * columns)), columns - 1);
  const cy = Math.min(Math.floor(f32(Math.min(Math.max(point[1], 0), 1) * rows)), rows - 1);
  return [cy, cx];
}

export class Layout {
  constructor() {
    this.tokenIds = [];
    this.segment = [];
    this.index = [];
    this.pos = [[], [], []];
    this.imagePositions = [];
    this.imageSizes = [];
    this.next = 0;
  }
  push(segment, index, t, hh, ww, ip = [0, 0], is = [0, 0]) {
    this.segment.push(segment);
    this.index.push(index);
    this.pos[0].push(t);
    this.pos[1].push(hh);
    this.pos[2].push(ww);
    this.imagePositions.push(ip);
    this.imageSizes.push(is);
  }
  addText(ids) {
    for (let k = 0; k < ids.length; k++) {
      this.push(SEGMENT.TEXT, this.tokenIds.length + k, this.next + k, this.next + k, this.next + k);
    }
    this.tokenIds.push(...ids);
    this.next += ids.length;
  }
  addImage(segment, grid, box, inside) {
    const [gh, gw] = grid;
    const start = this.next;
    const size = [f32(box[2] / gw), f32(box[3] / gh)];
    let k = 0;
    for (let r = 0; r < gh; r++) {
      for (let col = 0; col < gw; col++, k++) {
        const centre = [f32(box[0] + f32((col + 0.5) * size[0])), f32(box[1] + f32((r + 0.5) * size[1]))];
        let t = start, hh = start + r, ww = start + col;
        if (inside) {
          const [pr, pc] = patchUnder(centre, inside.grid);
          t = inside.start;
          hh = inside.start + pr;
          ww = inside.start + pc;
        }
        this.push(segment, k, t, hh, ww, centre, size);
      }
    }
    this.next += Math.max(gh, gw);
    return { start, grid };
  }
  addState(row, cursor, span) {
    const [pr, pc] = patchUnder(cursor, span.grid);
    this.push(SEGMENT.STATE, row, span.start, span.start + pr, span.start + pc);
  }
  addHead(count) {
    for (let k = 0; k < count; k++) this.push(SEGMENT.HEAD, k, this.next + k, this.next + k, this.next + k);
    this.next += count;
  }
}

export class DexterHost {
  constructor(tokenizer, c = CONFIG) {
    this.tokenizer = tokenizer;
    this.c = c;
    this.timestampIds = new Map();
  }
  encode(text) {
    return Array.from(this.tokenizer.encode(text, { add_special_tokens: false }).ids, Number);
  }
  timestampTokens(seconds) {
    const text = formatTimestamp(seconds);
    if (!this.timestampIds.has(text)) this.timestampIds.set(text, this.encode(text));
    return this.timestampIds.get(text);
  }
  promptIds(task, width, height) {
    let prompt = formatTaskPrompt(task, 'pc', width, height);
    if (!prompt.endsWith('\n')) prompt += '\n';
    return this.encode(prompt);
  }
  frameGrid(width, height) {
    const [rh, rw] = smartResize(height, width, this.c);
    return { resized: [rh, rw], tokens: [rh / this.c.factor, rw / this.c.factor] };
  }
  layout({ promptIds, frameTokens, foveaTokens, foveaBox, states, times }) {
    const c = this.c;
    const L = new Layout();
    L.addText(promptIds);
    L.addText([c.visionStartId]);
    const span = L.addImage(SEGMENT.FRAME, frameTokens, [0, 0, 1, 1], null);
    L.addText([c.visionEndId]);
    L.addText([c.visionStartId]);
    L.addImage(SEGMENT.FOVEA, foveaTokens, foveaBox, span);
    L.addText([c.visionEndId]);
    const ts = rebasedTimes(times);
    const n = states.length;
    for (let row = 0; row < n; row++) {
      const before = n - 1 - row;
      if (before && (before - c.actionOffset) % c.chunkRows === 0) L.addText(this.timestampTokens(ts[row]));
      L.addState(row, [states[row][0], states[row][1]], span);
    }
    L.addHead(c.headTokens);
    L.promptLength = promptIds.length;
    return L;
  }
  projection(states, width, height) {
    const c = this.c;
    const out = new Float32Array(states.length * 5);
    states.forEach((s, i) => {
      const norm = s.map((v) => f32((f32(v) - 0.5) / 0.5));
      out[i * 5] = f32((f32(f32(f32(norm[0] + 1) * 0.5) * width) - f32(c.pixelMeanXY[0])) / f32(c.pixelScalePx));
      out[i * 5 + 1] = f32((f32(f32(f32(norm[1] + 1) * 0.5) * height) - f32(c.pixelMeanXY[1])) / f32(c.pixelScalePx));
      out[i * 5 + 2] = norm[2];
      out[i * 5 + 3] = norm[3];
      out[i * 5 + 4] = norm[4];
    });
    return out;
  }
  prepareImages(rgbFrames, width, height, cursor) {
    const c = this.c;
    const { resized, tokens } = this.frameGrid(width, height);
    const [rh, rw] = resized;
    const small = rgbFrames.map((f) => resizeRGB(f, width, height, rw, rh));
    const frame = patchify(small, rw, rh, null, c);
    const { crop, box } = cropClamped(rgbFrames[rgbFrames.length - 1], width, height, cursor, c.foveaCropPx);
    const render = resizeRGB(crop, c.foveaCropPx, c.foveaCropPx, c.foveaRenderPx, c.foveaRenderPx);
    const fovea = patchify([render], c.foveaRenderPx, c.foveaRenderPx, null, c);
    const fg = c.foveaRenderPx / c.factor;
    return { frame, fovea, frameTokens: tokens, foveaTokens: [fg, fg], foveaBox: box };
  }
  preparePixels(width, height, cursor) {
    const c = this.c;
    const { resized, tokens } = this.frameGrid(width, height);
    const [rh, rw] = resized;
    const { origin, box } = foveaOrigin(width, height, cursor, c.foveaCropPx);
    const fg = c.foveaRenderPx / c.factor;
    return {
      resizeW: [resizeMatrix(width, rw, true), [width, rw]],
      resizeH: [resizeMatrix(height, rh, false), [rh, height]],
      origin: BigInt64Array.from(origin.map(BigInt)),
      frameTokens: tokens,
      foveaTokens: [fg, fg],
      foveaBox: box,
      frameGrid: [rh / c.patch, rw / c.patch],
      foveaGrid: [c.foveaRenderPx / c.patch, c.foveaRenderPx / c.patch],
    };
  }
  stepFeeds(layout, embedRows, projection, length) {
    const c = this.c;
    const real = layout.segment.length;
    if (real > length) throw new Error(`${real} tokens do not fit the ${length}-token step graph`);
    if (layout.tokenIds.length > c.textSlots) throw new Error(`${layout.tokenIds.length} text tokens do not fit ${c.textSlots} slots`);
    const fovea = layout.segment.filter((s) => s === SEGMENT.FOVEA).length;
    const frame = layout.segment.filter((s) => s === SEGMENT.FRAME).length;
    const starts = { 0: 0, 1: c.textSlots, 2: c.textSlots + c.historyRows, 4: c.textSlots + c.historyRows + fovea, 5: c.textSlots + c.historyRows + fovea + c.headTokens };
    const zero = starts[5] + frame;
    const gather = new BigInt64Array(length).fill(BigInt(zero));
    const positions = new BigInt64Array(3 * length);
    const imagePositions = new Float32Array(length * 2);
    const imageSizes = new Float32Array(length * 2);
    const crop = new Uint8Array(length);
    const prompt = new Uint8Array(length);
    for (let i = 0; i < real; i++) {
      gather[i] = BigInt(starts[layout.segment[i]] + layout.index[i]);
      for (let r = 0; r < 3; r++) positions[r * length + i] = BigInt(layout.pos[r][i]);
      imagePositions[i * 2] = layout.imagePositions[i][0];
      imagePositions[i * 2 + 1] = layout.imagePositions[i][1];
      imageSizes[i * 2] = layout.imageSizes[i][0];
      imageSizes[i * 2 + 1] = layout.imageSizes[i][1];
      crop[i] = layout.segment[i] === SEGMENT.FOVEA ? 1 : 0;
    }
    for (let i = 0; i < layout.promptLength; i++) prompt[i] = 1;
    const text = new Float32Array(c.textSlots * c.hidden);
    if (embedRows) text.set(embedRows(layout.tokenIds).subarray(0, layout.tokenIds.length * c.hidden));
    return {
      text_embeds: [text, [1, c.textSlots, c.hidden]],
      projection: [projection, [1, c.historyRows, 5]],
      gather_index: [gather, [1, length]],
      position_ids: [positions, [3, 1, length]],
      image_positions: [imagePositions, [1, length, 2]],
      image_sizes: [imageSizes, [1, length, 2]],
      crop_mask: [crop, [1, length], 'bool'],
      prompt_mask: [prompt, [1, length], 'bool'],
      valid_length: [BigInt64Array.from([BigInt(real)]), []],
      real,
    };
  }
  decide(pointer, statusLogits, gestureLogits, states) {
    const c = this.c;
    const current = states[states.length - 1];
    const held = current[2] > 0.5;
    const logits = Array.from(gestureLogits);
    if (held) for (const g of [4, 5, 6]) logits[g] = -Infinity;
    let gesture = 0;
    for (let g = 1; g < logits.length; g++) if (logits[g] > logits[gesture]) gesture = g;
    const max = Math.max(...statusLogits);
    const e = Array.from(statusLogits, (v) => Math.exp(v - max));
    const sum = e.reduce((a, b) => a + b, 0);
    const status = e.map((v) => v / sum);
    const x = Math.min(Math.max(pointer[0], 0), 1);
    const y = Math.min(Math.max(pointer[1], 0), 1);
    const rows = [];
    const leftFree = gesture === 4 || gesture === 5 || gesture === 6;
    for (let r = 0; r < c.chunkRows; r++) {
      const first = r === 0;
      const left = (gesture === 1 || (first && (gesture !== 0 || held)) || (gesture === 3 && r === 2)) && !leftFree;
      const right = gesture === 4 && first;
      const scroll = first && gesture === 5 ? 1 : first && gesture === 6 ? -1 : 0;
      rows.push([x, y, left ? 1 : 0, right ? 1 : 0, scroll]);
    }
    const complete = status[1] >= c.completeThreshold;
    const impossible = status[2] >= c.impossibleThreshold;
    let verdict = null;
    if (complete && (!impossible || status[1] >= status[2])) verdict = 'complete';
    else if (impossible) verdict = 'impossible';
    return { gesture, gestureName: GESTURES[gesture], status, verdict, rows, pointer: [x, y] };
  }
}

export class History {
  constructor(c = CONFIG) {
    this.c = c;
    this.frames = [];
    this.states = [];
    this.times = [];
    this.keep = 2 * (Math.ceil((c.inputFrameStrideMs * c.controlHz) / 1000) + 2);
  }
  clear() {
    this.frames = [];
    this.states = [];
    this.times = [];
  }
  observe(frame, state, t) {
    const newest = this.states[this.states.length - 1];
    if (newest) {
      const held = [2, 3].some((d) => newest[d] !== 0 && state[d] !== 0);
      if (held && newest[0] === state[0] && newest[1] === state[1]) {
        this.frames.pop();
        this.states.pop();
        this.times.pop();
      }
    }
    this.frames.push(frame);
    this.states.push(state);
    this.times.push(t);
    const drop = this.frames.length - this.keep - 1;
    if (drop >= 0) this.frames[drop] = null;
  }
  window() {
    const c = this.c;
    const end = this.states.length - 1;
    const rows = [];
    for (let h = 0; h < c.historyRows; h++) rows.push(Math.max(0, end - (c.historyRows - 1 - h)));
    const times = rows.map((r) => this.times[r]);
    const newestT = times[times.length - 1];
    let earlier = -1;
    for (let i = 0; i < times.length; i++) if (times[i] <= newestT - c.inputFrameStrideMs / 1000 + 1e-3) earlier = i;
    const slots = [earlier >= 0 ? earlier : times.length - 1, times.length - 1];
    return {
      frames: slots.map((s) => this.frames[rows[s]]),
      states: rows.map((r) => this.states[r].slice()),
      times,
    };
  }
}

export class Player {
  constructor(mouse, c = CONFIG) {
    this.mouse = mouse;
    this.c = c;
    this.steps = [];
    this.lastRequest = null;
    this.awaiting = false;
    this.requestAfter = 0;
    this.left = false;
    this.right = false;
    this.scrollAcc = 0;
    this.unreported = 0;
    this.lastTicked = -1;
  }
  takeStep(rows, readFrame, frame) {
    const start = Math.max(frame, this.lastTicked + 1, ...this.steps.map((s) => s.start + s.rows.length));
    const step = { start, rows, first: readFrame + this.c.actionOffset, read: readFrame };
    this.steps = this.steps.filter((s) => s.start + s.rows.length > frame).concat([step]);
    this.awaiting = false;
    const presses = [2, 3].some((c) => {
      let n = 0;
      let prev = false;
      for (const r of rows) {
        const d = r[c] >= 0.5;
        if (d && !prev) n++;
        prev = d;
      }
      return n >= 2;
    });
    this.requestAfter = presses ? start + rows.length : start + Math.max(1, rows.length - (step.first - step.read));
  }
  plan(frame) {
    const s = this.steps.find((st) => st.start <= frame && frame < st.start + st.rows.length);
    return s ? s.rows[frame - s.start] : null;
  }
  execute(row) {
    const [x, y, l, r, sc] = row;
    const left = l > 0.5;
    const right = r > 0.5;
    const scroll = Math.abs(sc) >= 0.5 ? sc : 0;
    const m = this.mouse;
    m.move(Math.min(Math.round(Math.min(Math.max(x, 0), 1) * m.width), m.width - 1), Math.min(Math.round(Math.min(Math.max(y, 0), 1) * m.height), m.height - 1));
    if (left && !this.left) m.leftDown();
    if (!left && this.left) m.leftUp();
    if (right && !this.right) m.rightDown();
    if (!right && this.right) m.rightUp();
    this.left = left;
    this.right = right;
    this.scrollAcc += scroll;
    const ticks = Math.trunc(this.scrollAcc);
    this.scrollAcc -= ticks;
    if (ticks) m.wheel(ticks);
    if (Math.abs(scroll) > Math.abs(this.unreported)) this.unreported = scroll;
  }
  tick(frame) {
    for (let f = this.lastTicked + 1; f < frame; f++) {
      const row = this.plan(f);
      if (row && (row[2] > 0.5 || row[3] > 0.5 || this.left || this.right || Math.abs(row[4]) >= 0.5)) this.execute(row);
    }
    this.lastTicked = frame;
    const row = this.plan(frame);
    if (row) this.execute(row);
  }
  observe(frame) {
    const due = this.lastRequest === null || (!this.awaiting && frame >= this.requestAfter && frame - this.lastRequest >= 1);
    if (due) {
      this.lastRequest = frame;
      this.awaiting = true;
    }
    const scroll = this.unreported;
    this.unreported = 0;
    const p = this.mouse.position();
    const x = Math.max(0, Math.min(1, p.x / this.mouse.width));
    const y = Math.max(0, Math.min(1, p.y / this.mouse.height));
    return { state: [x, y, this.left ? 1 : 0, this.right ? 1 : 0, scroll], request: due };
  }
}

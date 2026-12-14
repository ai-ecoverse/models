import { DexterHost, CONFIG } from './dexter.js';
import { GPU } from './kernels.js';
import { decoder } from './decoder.js';
import { vision } from './vision.js';
import { heads } from './heads.js';

async function fetchFile(url) {
  const response = await fetch(url);
  if (!response.ok) throw new Error(`Could not load ${url} (${response.status})`);
  return response;
}

class Embeddings {
  constructor(url) {
    this.url = url;
    this.rows = new Map();
  }

  async get(ids) {
    const groups = [];
    for (const id of [...new Set(ids)].sort((a, b) => a - b)) {
      if (this.rows.has(id)) continue;
      const last = groups.at(-1);
      if (last && last[1] + 1 === id) last[1] = id;
      else groups.push([id, id]);
    }
    const stride = CONFIG.hidden * 2;
    await Promise.all(groups.map(async ([start, end]) => {
      const first = start * stride;
      const last = (end + 1) * stride - 1;
      const response = await fetch(this.url, { headers: { Range: `bytes=${first}-${last}` } });
      if (response.status !== 206 || !response.headers.get('Content-Range')?.startsWith(`bytes ${first}-${last}/`)) {
        await response.body?.cancel();
        throw new Error('Dexter embedding table requires HTTP byte range support');
      }
      const data = await response.arrayBuffer();
      if (data.byteLength !== last - first + 1) throw new Error('Incomplete Dexter embedding rows');
      for (let id = start; id <= end; id++) {
        const half = new Float16Array(data, (id - start) * stride, CONFIG.hidden);
        this.rows.set(id, new Float32Array(half));
      }
    }));
    const rows = new Float32Array(ids.length * CONFIG.hidden);
    ids.forEach((id, i) => rows.set(this.rows.get(id), i * CONFIG.hidden));
    return rows;
  }
}

async function checkDevice(gpu) {
  const count = gpu.buffer(4);
  gpu.begin();
  gpu.dispatch('Subgroup check', [1], {}, { count: [count, 'f32'] }, 32, `
    let n = subgroupAdd(1.0f);
    if (lane == 0) { count[0] = n; }
  `);
  const [size] = await gpu.read(count, 1);
  count.destroy();
  if (size !== 32) throw new Error('Dexter needs a 32-thread workgroup to fit in one subgroup');
}

export class DexterWebGPU {
  static async load(base, tokenizer) {
    const adapter = await navigator.gpu?.requestAdapter();
    if (!adapter || !adapter.features.has('shader-f16') || !adapter.features.has('subgroups') ||
        adapter.limits.maxStorageBuffersPerShaderStage < 10 || typeof Float16Array === 'undefined') {
      throw new Error('Dexter needs WebGPU with shader-f16, subgroups, ten storage bindings and Float16Array');
    }
    const device = await adapter.requestDevice({
      requiredFeatures: ['shader-f16', 'subgroups'],
      requiredLimits: { maxStorageBuffersPerShaderStage: 10 },
    });
    try {
      const gpu = new GPU(device);
      await checkDevice(gpu);
      const index = await (await fetchFile(base + 'webgpu.json')).json();
      const load = async name => {
        const data = await (await fetchFile(base + name + '.onnx_data')).arrayBuffer();
        return gpu.load(index[name], data);
      };
      const step = await load('step_q8');
      const image = await load('vision_fp16');
      await device.queue.onSubmittedWorkDone();
      gpu.check();
      return new DexterWebGPU(gpu, step, image, tokenizer, base);
    } catch (error) {
      device.destroy();
      throw error;
    }
  }

  constructor(gpu, step, image, tokenizer, base) {
    this.gpu = gpu;
    this.step = step;
    this.image = image;
    this.host = new DexterHost(tokenizer);
    this.embed = new Embeddings(base + 'embed_tokens_fp16.bin');
  }

  async predict({ frames, width, height, task, states, times }) {
    if (this.released) throw new Error('Dexter model has been released');
    if (this.running) throw new Error('Await the previous prediction first');
    if (!Number.isInteger(width) || !Number.isInteger(height) || Math.min(width, height) < CONFIG.foveaCropPx ||
        width * height * 8 > this.gpu.device.limits.maxStorageBufferBindingSize ||
        frames.length !== 2 || !frames.every(f => ArrayBuffer.isView(f) && f.byteLength === width * height * 4)) {
      throw new Error('Expected two RGBA frames large enough for a 224 px crop');
    }
    if (states.length !== CONFIG.historyRows || times.length !== CONFIG.historyRows) {
      throw new Error('Expected 60 cursor states and timestamps');
    }
    this.running = true;
    try {
      const { gpu, host } = this;
      gpu.check();
      const pixels = host.preparePixels(width, height, states.at(-1));
      const promptIds = host.promptIds(task, width, height);
      const layout = host.layout({ ...pixels, promptIds, states, times });
      if (layout.tokenIds.length > CONFIG.textSlots) throw new Error('Too many text tokens for Dexter');
      const rows = await this.embed.get(layout.tokenIds);
      const feeds = host.stepFeeds(layout, () => rows, host.projection(states, width, height), layout.segment.length);
      gpu.begin();
      const [frame, fovea] = vision(gpu, this.image, frames, width, height, pixels);
      gpu.submit();
      gpu.begin();
      const hidden = decoder(gpu, this.step, feeds, frame, fovea);
      const result = await heads(gpu, this.step, hidden, feeds);
      gpu.check();
      return {
        ...host.decide(result.pointer, result.status, result.gesture, states),
        statusLogits: result.status, gestureLogits: result.gesture, heatmap: result.heatmap,
        foveaBox: pixels.foveaBox, real: feeds.real,
      };
    } finally {
      this.running = false;
    }
  }

  release() {
    this.released = true;
    this.gpu.device.destroy();
  }
}

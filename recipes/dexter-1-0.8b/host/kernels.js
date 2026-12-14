const round = n => Math.ceil(n / 4) * 4;

export class GPU {
  constructor(device) {
    this.device = device;
    this.buffers = new Map();
    this.pipelines = new Map();
    device.addEventListener('uncapturederror', event => { this.error = event.error; });
    device.lost.then(info => { this.error = new Error(info.message || 'WebGPU device lost'); });
    this.retired = [];
  }

  buffer(size, data) {
    const buffer = this.device.createBuffer({
      size: round(size),
      usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_SRC | GPUBufferUsage.COPY_DST,
      mappedAtCreation: !!data,
    });
    if (data) {
      new Uint8Array(buffer.getMappedRange()).set(new Uint8Array(data.buffer, data.byteOffset, data.byteLength));
      buffer.unmap();
    }
    return buffer;
  }

  temp(name, size, data) {
    let buffer = this.buffers.get(name);
    if (!buffer || buffer.size < size) {
      if (buffer) this.retired.push(buffer);
      buffer = this.buffer(size);
      this.buffers.set(name, buffer);
    }
    if (data) this.device.queue.writeBuffer(buffer, 0, data);
    return buffer;
  }

  begin() {
    this.encoder = this.device.createCommandEncoder();
    this.pass = this.encoder.beginComputePass();
  }

  submit() {
    this.pass.end();
    this.finish();
  }

  finish() {
    this.device.queue.submit([this.encoder.finish()]);
    for (const buffer of this.retired.splice(0)) buffer.destroy();
  }

  dispatch(label, grid, inputs, outputs, size, body) {
    const entries = [];
    function bind(args, access) {
      return Object.entries(args).map(([name, arg]) => {
        const [buffer, type] = Array.isArray(arg) ? arg : [arg, 'vec4h'];
        const binding = entries.length;
        entries.push({ binding, resource: { buffer } });
        return `@group(0) @binding(${binding}) var<storage, ${access}> ${name}: array<${type}>;`;
      }).join('\n');
    }
    const code = `enable f16;
      enable subgroups;
      ${bind(inputs, 'read')}
      ${bind(outputs, 'read_write')}
      @compute @workgroup_size(${size})
      fn main(@builtin(global_invocation_id) id: vec3u,
              @builtin(workgroup_id) group: vec3u,
              @builtin(local_invocation_index) lane: u32) {
        ${body}
      }`;
    let pipeline = this.pipelines.get(code);
    if (!pipeline) {
      const module = this.device.createShaderModule({ code, label });
      pipeline = this.device.createComputePipeline({ label, layout: 'auto', compute: { module } });
      if (this.pipelines.size >= 256) this.pipelines.clear();
      this.pipelines.set(code, pipeline);
    }
    const bindings = this.device.createBindGroup({ layout: pipeline.getBindGroupLayout(0), entries });
    const run = pass => {
      pass.setPipeline(pipeline);
      pass.setBindGroup(0, bindings);
      pass.dispatchWorkgroups(...grid);
    };
    this.recording?.push(run);
    run(this.pass);
  }

  async read(buffer, count) {
    const size = count * 4;
    const target = this.device.createBuffer({ size, usage: GPUBufferUsage.MAP_READ | GPUBufferUsage.COPY_DST });
    this.pass.end();
    this.encoder.copyBufferToBuffer(buffer, 0, target, 0, size);
    this.finish();
    try {
      await target.mapAsync(GPUMapMode.READ);
      return new Float32Array(target.getMappedRange()).slice();
    } finally {
      target.destroy();
    }
  }

  unpack(packed, scales, [n, blocks], fp32) {
    const type = fp32 ? 'f32' : 'f16';
    const k = blocks * 32;
    const weight = this.buffer(n * k * (fp32 ? 4 : 2));
    this.dispatch('Unpack Q8', [n / 16, k / 16], { packed: [packed, 'u32'], scales: [scales, type] }, { weight: [weight, `vec4<${type}>`] }, '4, 4', `
      let row = id.x * 4;
      let col = id.y;
      var v: mat4x4<${type}>;
      for (var j = 0u; j < 4; j++) {
        let q = unpack4xU8(packed[(row + j) * ${k / 4}u + col]);
        v[j] = (vec4<${type}>(q) - 128.0) * scales[(row + j) * ${blocks}u + col / 8];
      }
      let t = transpose(v);
      for (var j = 0u; j < 4; j++) {
        weight[(col * 4 + j) * ${n / 4}u + id.x] = t[j];
      }
    `);
    return weight;
  }

  load(index, bytes) {
    const result = {};
    const scratch = [];
    const read = ([, location]) => {
      const data = Array.isArray(location)
        ? new Uint8Array(bytes, ...location)
        : Uint8Array.fromBase64(location);
      return this.buffer(data.byteLength, data);
    };
    this.begin();
    for (const [key, items] of Object.entries(index)) {
      if (key.endsWith('_scales')) continue;
      if (key.endsWith('_Q8')) {
        const name = key.slice(0, -3);
        result[name] = items.map((item, i) => {
          const packed = read(item);
          const scales = read(index[name + '_scales'][i]);
          scratch.push(packed, scales);
          return this.unpack(packed, scales, item[0], name === 'prompt' || name === 'key');
        });
      } else if (key === 'hw') {
        result[key] = items.map(item => {
          const src = read(item);
          const dst = this.buffer(src.size);
          this.dispatch('Pack head weights', [768, 12], { src }, { dst }, 16, `
            dst[group.x * 192 + group.y * 16 + lane] = src[(group.y * 768 + group.x) * 16 + lane];
          `);
          scratch.push(src);
          return dst;
        });
      } else {
        result[key] = items.map(read);
      }
    }
    this.submit();
    for (const buffer of scratch) buffer.destroy();
    return result;
  }

  check() {
    if (this.error) throw this.error;
  }
}

const generate = (count, fn) => Array.from({ length: count }, (_, i) => fn(i)).join('\n');

export function matmul(gpu, a, b, out, m, n, k, batches = 1, repeat = 1, mask = '') {
  const x = n % 64 === 0 ? 8 : 4;
  const y = 32 / x;
  gpu.dispatch('MatMul', [n / (x * 8), Math.ceil(m / (4 * y)), batches], { a, b }, { out }, `${x}, ${y}`, `
    let row = id.y * 4;
    ${m % (4 * y) ? `if (row >= ${m}u) { return; }` : ''}
    let aBase = id.z * ${m * k / 4}u;
    let bBase = (id.z / ${repeat}u) * ${n * k / 4}u;
    let outBase = id.z * ${m * n / 4}u;
    let col = id.x * 2;
    ${generate(4, i => `var p${i} = vec4h(); var q${i} = vec4h();`)}
    ${mask === 'query' ? 'if (col * 4 >= row + 4) { return; }' : ''}
    for (var t = 0u; t < ${mask === 'value' ? 'row / 4 + 1u' : k / 4 + 'u'}; t++) {
      ${generate(4, i => `let a${i} = a[aBase + ${m % 4 ? `min(row + ${i}u, ${m - 1}u)` : `(row + ${i}u)`} * ${k / 4}u + t];`)}
      ${generate(4, j => `
        let offset${j} = bBase + (4 * t + ${j}u) * ${n / 4}u + col;
        let b${j} = b[offset${j}];
        let c${j} = b[offset${j} + 1];
        ${generate(4, i => `
          p${i} += a${i}[${j}] * b${j};
          q${i} += a${i}[${j}] * c${j};
        `)}
      `)}
    }
    ${generate(4, i => `
      if (row + ${i}u < ${m}u) {
        let o = outBase + (row + ${i}u) * ${n / 4}u + col;
        out[o] = p${i};
        out[o + 1] = q${i};
      }
    `)}
  `);
}

export function attention(gpu, q, kt, v, out, length, dim, heads, valid, causal = false) {
  const size = heads * length * length * 2;
  const scores = gpu.temp(causal ? 'textScores' : 'scores', size);
  const probs = causal ? gpu.temp('probs', size) : scores;
  const repeat = causal ? 4 : 1;
  matmul(gpu, q, kt, scores, length, length, dim, heads, repeat, causal ? 'query' : '');
  if (causal) {
    gpu.dispatch('Causal softmax', [length, heads], { scores }, { probs }, 32, `
    let base = (group.y * ${length}u + group.x) * ${length / 4}u;
    let limit = group.x + 1;
    var peak = -65504.0;
    for (var i = lane; i < ${length / 4}u; i += 32) {
      let x = select(vec4f(-65504), vec4f(scores[base + i]), i * 4 + vec4u(0, 1, 2, 3) < vec4u(limit));
      peak = max(peak, max(max(x.x, x.y), max(x.z, x.w)));
    }
    peak = subgroupMax(peak);
    var sum = 0.0;
    var values: array<vec4f, ${Math.ceil(length / 128)}>;
    for (var i = lane; i < ${length / 4}u; i += 32) {
      let x = select(vec4f(-65504), vec4f(scores[base + i]), i * 4 + vec4u(0, 1, 2, 3) < vec4u(limit));
      let e = exp(x - peak);
      values[i / 32] = e;
      sum += dot(e, vec4f(1));
    }
    let scale = 1.0 / subgroupAdd(sum);
    for (var i = lane; i < ${length / 4}u; i += 32) {
      probs[base + i] = vec4h(values[i / 32] * scale);
    }
    `);
  } else {
    const chunks = Math.ceil(length / 128);
    gpu.dispatch('Visual softmax', [length, heads], {}, { scores }, 32, `
      let base = (group.y * ${length}u + group.x) * ${length / 4}u + lane;
      var peak = vec4h(-65504);
      ${generate(chunks, i => `
        var s${i} = vec4h(-65504);
        if (lane * 4 + ${i * 128}u < ${valid}u) { s${i} = scores[base + ${i * 32}u]; }
        peak = max(peak, s${i});
      `)}
      let top = subgroupMax(max(max(peak.x, peak.y), max(peak.z, peak.w)));
      var sum = vec4f();
      ${generate(chunks, i => `
        let e${i} = exp(vec4f(s${i}) - f32(top));
        sum += e${i};
      `)}
      let scale = 1.0 / subgroupAdd(dot(sum, vec4f(1)));
      ${generate(chunks, i => `
        if (lane * 4 + ${i * 128}u < ${length}u) { scores[base + ${i * 32}u] = vec4h(e${i} * scale); }
      `)}
    `);
  }
  matmul(gpu, probs, v, out, length, dim, length, heads, repeat, causal ? 'value' : '');
}

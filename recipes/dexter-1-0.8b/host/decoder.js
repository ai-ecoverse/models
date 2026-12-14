import { matmul, attention } from './kernels.js';

function normalize(gpu, x, weight, h, m, residual) {
  gpu.dispatch('RMSNorm', [m], residual ? { residual, weight } : { weight }, { x, h }, 32, `
    let base = group.x * 256;
    var sum = 0.0;
    for (var j = lane; j < 256; j += 32) {
      let z = x[base + j] ${residual ? '+ residual[base + j]' : ''};
      ${residual ? 'x[base + j] = z;' : ''}
      sum += dot(vec4f(z), vec4f(z));
    }
    let scale = inverseSqrt(subgroupAdd(sum) / 1024.0 + 1e-6);
    for (var j = lane; j < 256; j += 32) {
      h[base + j] = vec4h(vec4f(x[base + j]) * scale * vec4f(weight[j]));
    }
  `);
}

function linearAttention(gpu, w, h, mix, m, layer) {
  const qkv = gpu.temp('qkv', m * 6144 * 2);
  const z = gpu.temp('z', m * 2048 * 2);
  const a = gpu.temp('a', m * 16 * 2);
  const b = gpu.temp('b', m * 16 * 2);
  matmul(gpu, h, w.la_qkv[layer], qkv, m, 6144, 1024);
  matmul(gpu, h, w.la_z[layer], z, m, 2048, 1024);
  gpu.dispatch('Project delta gates', [m, 4], { h, wa: w.la_a[layer], wb: w.la_b[layer] }, { a, b }, 32, `
    var ua = vec4f();
    var ub = vec4f();
    for (var i = lane; i < 256; i += 32) {
      let x = h[group.x * 256 + i];
      for (var j = 0u; j < 4; j++) {
        let idx = (i * 4 + j) * 4 + group.y;
        ua += vec4f(x[j] * wa[idx]);
        ub += vec4f(x[j] * wb[idx]);
      }
    }
    let ra = subgroupAdd(ua);
    let rb = subgroupAdd(ub);
    if (lane == 0) {
      a[group.x * 4 + group.y] = vec4h(ra);
      b[group.x * 4 + group.y] = vec4h(rb);
    }
  `);
  const q = gpu.temp('q', m * 2048 * 2);
  const k = gpu.temp('k', m * 2048 * 2);
  const v = gpu.temp('v', m * 2048 * 2);
  gpu.dispatch('Causal convolution', [m, 48], { qkv, weight: w.conv[layer] }, { q, k, v }, 32, `
    let col = group.y * 32 + lane;
    var y = vec4h();
    for (var t = 0u; t < 4; t++) {
      if (group.x + t >= 3) {
        let f = vec4h(weight[col * 4][t], weight[col * 4 + 1][t], weight[col * 4 + 2][t], weight[col * 4 + 3][t]);
        y += qkv[(group.x + t - 3) * 1536 + col] * f;
      }
    }
    y = y / (1h + exp(-y));
    let i = group.x * 512 + col % 512;
    let norm = inverseSqrt(subgroupAdd(dot(vec4f(y), vec4f(y))) + 1e-6);
    if (col < 512) { q[i] = vec4h(vec4f(y) * norm); }
    else if (col < 1024) { k[i] = vec4h(vec4f(y) * norm); }
    else { v[i] = y; }
  `);
  const gates = gpu.temp('gates', m * 16 * 8);
  gpu.dispatch('Delta gates', [m / 4], {
    a: [a, 'f16'], b: [b, 'f16'], bias: [w.dt_bias[layer], 'f32'], scale: [w.decay_scale[layer], 'f32'],
  }, { gates: [gates, 'vec2f'] }, 64, `
    let j = id.x % 16;
    let biased = f32(a[id.x]) + bias[j];
    let dt = max(0.0, biased) + log(1.0 + exp(-abs(biased)));
    gates[id.x] = vec2f(exp(scale[j] * dt), 1.0 / (1.0 + exp(-f32(b[id.x]))));
  `);
  const core = gpu.temp('core', m * 2048 * 2);
  gpu.dispatch('Delta recurrence', [32, 16], { q, k, v, gates: [gates, 'vec2f'] }, { core }, 32, `
    var state: mat4x4f;
    for (var t = 0u; t < ${m}u; t++) {
      let row = t * 16 + group.y;
      let key = vec4f(k[row * 32 + lane]);
      let query = vec4f(q[row * 32 + lane]);
      let gate = gates[row];
      let offset = row * 32 + group.x;
      state *= gate.x;
      let delta = gate.y * (vec4f(v[offset]) - subgroupAdd(state * key));
      for (var j = 0u; j < 4; j++) {
        state[j] += key[j] * delta;
      }
      let y = subgroupAdd(state * query) * 0.08838834765;
      if (lane == 0) { core[offset] = vec4h(y); }
    }
  `);
  const gated = gpu.temp('gated', m * 2048 * 2);
  gpu.dispatch('Gated RMSNorm', [m * 16], { core, z, weight: w.gnorm[layer] }, { gated }, 32, `
    let y = vec4f(core[id.x]);
    let gate = vec4f(z[id.x]);
    let scale = inverseSqrt(subgroupAdd(dot(y, y)) / 128.0 + 1e-6);
    gated[id.x] = vec4h(y * scale * vec4f(weight[lane]) * gate / (1.0 + exp(-gate)));
  `);
  matmul(gpu, gated, w.la_out[layer], mix, m, 1024, 2048);
}

function fullAttention(gpu, w, h, mix, m, layer, norm, positions) {
  const q = gpu.temp('q', m * 2048 * 2);
  const k = gpu.temp('k', m * 2048 * 2);
  const v = gpu.temp('v', m * 2048 * 2);
  const gate = gpu.temp('z', m * 2048 * 2);
  matmul(gpu, h, w.q[layer], q, m, 2048, 1024);
  matmul(gpu, h, w.k[layer], k, m, 512, 1024);
  matmul(gpu, h, w.v[layer], v, m, 512, 1024);
  matmul(gpu, h, w.gate[layer], gate, m, 2048, 1024);
  const queries = gpu.temp('queries', m * 2048 * 2);
  const keys = gpu.temp('keys', m * 512 * 2);
  const values = gpu.temp('values', m * 512 * 2);
  gpu.dispatch('Rotary embedding', [m, 10], {
    q: [q, 'f16'], k: [k, 'f16'], v: [v, 'f16'], qw: [w.ln[norm], 'f16'], kw: [w.ln[norm + 1], 'f16'],
    pos: [positions, 'u32'],
  }, { queries: [queries, 'f16'], keys: [keys, 'f16'], values: [values, 'f16'] }, 32, `
    let isQ = group.y < 8;
    let head = group.y % 8;
    let row = group.x;
    let base = (row * select(2u, 8u, isQ) + head) * 256;
    var x: array<f32, 8>;
    var sum = 0.0;
    for (var j = 0u; j < 8; j++) {
      let col = j * 32 + lane;
      var val: f32;
      if (isQ) { val = f32(q[base + col]); } else { val = f32(k[base + col]); }
      sum += val * val;
      x[j] = val * f32(select(kw[col], qw[col], isQ));
    }
    let scale = inverseSqrt(subgroupAdd(sum) / 256.0 + 1e-6);
    let axis = lane % 3;
    let theta = f32(pos[axis * ${m}u + row]) * pow(10000000.0, -f32(lane) / 32.0);
    let rotated = vec2f(x[0], x[1]) * cos(theta) + vec2f(-x[1], x[0]) * sin(theta);
    x[0] = rotated.x;
    x[1] = rotated.y;
    for (var j = 0u; j < 8; j++) {
      let col = j * 32 + lane;
      let offset = (head * ${m}u + row) * 256 + col;
      if (isQ) {
        queries[offset] = f16(x[j] * scale / 16.0);
      } else {
        keys[(head * 256 + col) * ${m}u + row] = f16(x[j] * scale);
        values[offset] = v[base + col];
      }
    }
  `);
  const core = gpu.temp('core', m * 2048 * 2);
  attention(gpu, queries, keys, values, core, m, 256, 8, m, true);
  const gated = gpu.temp('gated', m * 2048 * 2);
  gpu.dispatch('Attention gate', [m, 8], { core, gate }, { gated }, 64, `
    let i = (group.x * 8 + group.y) * 64 + lane;
    gated[i] = core[(group.y * ${m}u + group.x) * 64 + lane] / (1h + exp(-gate[i]));
  `);
  matmul(gpu, gated, w.o[layer], mix, m, 1024, 2048);
}

export function decoder(gpu, w, feeds, frame, fovea) {
  const length = feeds.real;
  const m = Math.ceil(length / 32) * 32;
  const projection = gpu.temp('projection', 60 * 5 * 4, feeds.projection[0]);
  const text = gpu.temp('text', 256 * 1024 * 4, feeds.text_embeds[0]);
  const indices = new Uint32Array(m);
  indices.set(Uint32Array.from(feeds.gather_index[0], Number));
  const index = gpu.temp('index', m * 4, indices);
  const pos = new Uint32Array(3 * m);
  for (let i = 0; i < length * 3; i++) pos[Math.floor(i / length) * m + i % length] = Number(feeds.position_ids[0][i]);
  const positions = gpu.temp('positions', pos.byteLength, pos);
  const x = gpu.temp('hidden', m * 1024 * 2);
  const h = gpu.temp('normalized', m * 1024 * 2);
  const mix = gpu.temp('residual', m * 1024 * 2);
  const headStart = 316 + fovea.dims[1];
  gpu.dispatch('Assemble sequence', [m], {
    text: [text, 'vec4f'], projection: [projection, 'f32'], weight: w.state_proj[0], bias: w.state_proj_b[0],
    heads: w.head_tokens[0], frame: [frame.gpuBuffer, 'vec4f'], fovea: [fovea.gpuBuffer, 'vec4f'], index: [index, 'u32'],
  }, { x }, 256, `
    let i = index[group.x];
    var y = vec4h();
    if (i < 256) {
      y = vec4h(text[i * 256 + lane]);
    } else if (i < 316) {
      for (var j = 0u; j < 5; j++) {
        y += f16(projection[(i - 256) * 5 + j]) * weight[j * 256 + lane];
      }
      y += bias[lane];
    } else if (i < ${headStart}u) {
      y = vec4h(fovea[(i - 316) * 256 + lane]);
    } else if (i < ${headStart + 4}u) {
      y = heads[(i - ${headStart}u) * 256 + lane];
    } else {
      y = vec4h(frame[(i - ${headStart + 4}u) * 256 + lane]);
    }
    x[id.x] = y;
  `);
  const up = gpu.temp('up', m * 3584 * 2);
  const gate = gpu.temp('gate', m * 3584 * 2);
  let norm = 0;
  let full = 0;
  let linear = 0;
  normalize(gpu, x, w.ln[norm++], h, m);
  for (let layer = 0; layer < 24; layer++) {
    if (layer % 4 === 3) {
      fullAttention(gpu, w, h, mix, m, full++, norm, positions);
      norm += 2;
    } else {
      linearAttention(gpu, w, h, mix, m, linear++);
    }
    normalize(gpu, x, w.ln[norm++], h, m, mix);
    matmul(gpu, h, w.mgate[layer], gate, m, 3584, 1024);
    matmul(gpu, h, w.up[layer], up, m, 3584, 1024);
    gpu.dispatch('SwiGLU', [m * 7], { gate }, { up }, 128, `
      let y = gate[id.x];
      up[id.x] *= y / (1h + exp(-y));
    `);
    matmul(gpu, up, w.down[layer], mix, m, 1024, 3584);
    normalize(gpu, x, w.ln[norm++], h, m, mix);
  }
  return h;
}

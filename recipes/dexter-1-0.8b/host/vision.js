import { visionTables } from './dexter.js';
import { matmul, attention } from './kernels.js';

function resize(gpu, frames, width, height, image, patches, origin) {
  const { grid, name, start } = image;
  const [dh, dw] = grid.map(x => x * 16);
  const crop = name === 'fovea';
  const sw = crop ? 224 : width;
  const sh = crop ? 224 : height;
  const rgb = gpu.temp(name + 'Rgb', dw * sh * 2 * 4);
  gpu.dispatch('Resize width', [dw / 32, sh, crop ? 1 : 2], { frames: [frames, 'u32'], origin: [origin, 'u32'] }, { rgb: [rgb, 'u32'] }, 32, `
    let x = id.x;
    let img = ${crop ? '1u' : 'id.z'};
    let base = (img * ${height}u + id.y + origin[${crop ? 1 : 2}]) * ${width}u + origin[${crop ? 0 : 2}];
    let center = (f32(x) + 0.5) * ${sw}.0 / ${dw}.0;
    let span = max(1.0, ${sw}.0 / ${dw}.0);
    var total = 0.0;
    var value = vec4f();
    for (var j = u32(max(0.0, center - span + 0.5)); j < min(${sw}u, u32(center + span + 0.5)); j++) {
      let w = max(0.0, 1.0 - abs(f32(j) + 0.5 - center) / span);
      value += w * vec4f(unpack4xU8(frames[base + j]));
      total += w;
    }
    rgb[(id.z * ${sh}u + id.y) * ${dw}u + x] = pack4xU8(vec4u(round(value / total)));
  `);
  gpu.dispatch('Resize height and patchify', [dw / 32, dh, 2], { rgb: [rgb, 'u32'] }, { patches: [patches, 'f16'] }, 32, `
    let x = id.x;
    let y = id.y;
    let center = (f32(y) + 0.5) * ${sh}.0 / ${dh}.0;
    let span = max(1.0, ${sh}.0 / ${dh}.0);
    var total = 0.0;
    var value = vec4f();
    for (var j = u32(max(0.0, center - span + 0.5)); j < min(${sh}u, u32(center + span + 0.5)); j++) {
      let w = max(0.0, 1.0 - abs(f32(j) + 0.5 - center) / span);
      let offset = (${crop ? '0u' : 'id.z'} * ${sh}u + j) * ${dw}u + x;
      value += w * vec4f(unpack4xU8(rgb[offset]));
      total += w;
    }
    let pixel = vec4h(round(value / total) / 127.5 - 1.0);
    let tile = (y / 32 * ${dw / 32}u + x / 32) * 4 + y / 16 % 2 * 2 + x / 16 % 2;
    let base = (tile + ${start}u) * 1536 + id.z * 256 + y % 16 * 16 + x % 16;
    patches[base] = pixel.x;
    patches[base + 512] = pixel.y;
    patches[base + 1024] = pixel.z;
  `);
}

function addPosition(gpu, w, x, { start, table }) {
  const { count, index, weights } = table;
  gpu.dispatch('Patch positions', [count], { index: [index, 'u32'], weights: [weights, 'f32'], pos: w.pos_embed[0], bias: w.patch_b[0] }, { x }, 192, `
    var y = vec4h();
    for (var j = 0u; j < 4; j++) {
      let i = j * ${count}u + group.x;
      y += pos[index[i] * 192 + lane] * f16(weights[i]);
    }
    let offset = id.x + ${start * 192}u;
    x[offset] = x[offset] + bias[lane] + y;
  `);
}

function normalize(gpu, w, x, h, m, layer, residual, bias) {
  const inputs = { weight: w.ln[layer], shift: w.ln_b[layer] };
  if (residual) Object.assign(inputs, { residual, bias });
  gpu.dispatch('LayerNorm', [m], inputs, { x, h }, 32, `
    let base = group.x * 192;
    var sum = 0.0;
    var sum2 = 0.0;
    for (var j = lane; j < 192; j += 32) {
      let i = base + j;
      ${residual ? 'x[i] += residual[i] + bias[j];' : ''}
      let y = vec4f(x[i]);
      sum += dot(y, vec4f(1));
      sum2 += dot(y, y);
    }
    let mean = subgroupAdd(sum) / 768.0;
    let scale = inverseSqrt(max(0.0, subgroupAdd(sum2) / 768.0 - mean * mean) + 1e-6);
    for (var j = lane; j < 192; j += 32) {
      h[base + j] = vec4h((vec4f(x[base + j]) - mean) * scale * vec4f(weight[j]) + vec4f(shift[j]));
    }
  `);
}

function attend(gpu, w, projected, merged, layer, { start, table }) {
  const { count, rope } = table;
  const length = Math.ceil(count / 64) * 64;
  const q = gpu.temp('vq', length * 768 * 2);
  const k = gpu.temp('vk', length * 768 * 2);
  const v = gpu.temp('vv', length * 768 * 2);
  const inputs = { rope: [rope, 'f32'] };
  for (const [j, key] of ['q', 'k', 'v'].entries()) {
    inputs[key + 'x'] = [projected[j], 'f16'];
    inputs[key + 'b'] = [w.hb[3 * layer + j], 'f16'];
  }
  gpu.dispatch('Visual rotary embedding', [length, 12], inputs, { q: [q, 'f16'], k: [k, 'f16'], v: [v, 'f16'] }, 32, `
    let row = group.x;
    let head = group.y;
    let col = head * 64 + lane;
    let pos = row * 64 + lane;
    let src = (row + ${start}u) * 768 + col;
    let dst = (head * ${length}u + row) * 64 + lane;
    let kt = (head * 64 + lane) * ${length}u + row;
    var query = vec2h();
    var key = vec2h();
    var value = vec2h();
    if (row < ${count}u) {
      let c = f16(rope[pos]);
      let s = f16(rope[pos + 32]);
      let rot = mat2x2h(c, s, -s, c);
      query = rot * vec2h(qx[src] + qb[col], qx[src + 32] + qb[col + 32]) * 0.125h;
      key = rot * vec2h(kx[src] + kb[col], kx[src + 32] + kb[col + 32]);
      value = vec2h(vx[src] + vb[col], vx[src + 32] + vb[col + 32]);
    }
    q[dst] = query.x;
    q[dst + 32] = query.y;
    k[kt] = key.x;
    k[kt + ${length * 32}u] = key.y;
    v[dst] = value.x;
    v[dst + 32] = value.y;
  `);
  const result = gpu.temp('attn', length * 768 * 2);
  attention(gpu, q, k, v, result, length, 64, 12, count);
  gpu.dispatch('Merge heads', [count], { result }, { merged }, 192, `
    merged[${start * 192}u + id.x] = result[(lane / 16 * ${length}u + group.x) * 16 + lane % 16];
  `);
}

function gelu(gpu, x, bias, rows, exact = false) {
  gpu.dispatch('Bias GELU', [rows * 6], { bias }, { x }, 128, `
    let y = vec4f(x[id.x] + bias[id.x % 768]);
    ${exact ? `
    let u = abs(y) * 0.7071067811865476;
    let t = 1.0 / (1.0 + 0.3275911 * u);
    let p = ((((1.061405429 * t - 1.453152027) * t + 1.421413741) * t - 0.284496736) * t + 0.254829592) * t;
    let erf = sign(y) * (1.0 - p * exp(-u * u));
    x[id.x] = vec4h(0.5 * y * (1.0 + erf));
    ` : `
    let z = 1.59576912 * y * (1.0 + 0.044715 * y * y);
    x[id.x] = vec4h(y / (1.0 + exp(clamp(-z, vec4f(-80), vec4f(80)))));
    `}
  `);
}

function constants(gpu, grid, name) {
  const { posIndex, posWeight, cos, sin, count } = visionTables(...grid);
  const rope = cos.slice();
  for (let i = 0; i < count; i++) rope.set(sin.subarray(i * 64, i * 64 + 32), i * 64 + 32);
  const put = (key, array) => gpu.temp(name + key, array.byteLength, array);
  return {
    count, index: put('index', Uint32Array.from(posIndex, Number)),
    weights: put('weight', posWeight), rope: put('rope', rope),
  };
}

export function vision(gpu, w, frames, width, height, pixels) {
  const size = width * height * 4;
  const input = gpu.temp('frames', size * 2, frames[0]);
  gpu.device.queue.writeBuffer(input, size, frames[1]);
  const origin = gpu.temp('origin', 12, Uint32Array.of(Number(pixels.origin[0]), Number(pixels.origin[1]), 0));
  const shape = [width, height, ...pixels.frameGrid, ...pixels.foveaGrid].join(',');
  if (gpu.visualPlan?.shape === shape) {
    for (const run of gpu.visualPlan.commands) run(gpu.pass);
    return gpu.visualPlan.tokens;
  }
  gpu.recording = [];
  let rows = 0;
  const images = ['frame', 'fovea'].map(name => {
    const grid = pixels[name + 'Grid'];
    const table = constants(gpu, grid, name);
    const start = rows;
    rows += table.count;
    return { name, grid, start, table };
  });
  const bySize = [...images].sort((a, b) => b.table.count - a.table.count);
  const patches = gpu.temp('patches', rows * 1536 * 2);
  for (const image of images) resize(gpu, input, width, height, image, patches, origin);
  const x = gpu.temp('visual', rows * 768 * 2);
  const h = gpu.temp('norm', rows * 768 * 2);
  const merged = gpu.temp('merged', rows * 768 * 2);
  const mix = gpu.temp('mix', rows * 768 * 2);
  const projected = ['qx', 'kx', 'vx'].map(name => gpu.temp(name, rows * 768 * 2));
  const fc = gpu.temp('fc', rows * 3072 * 2);
  matmul(gpu, patches, w.patch[0], x, rows, 768, 1536);
  for (const image of images) addPosition(gpu, w, x, image);
  normalize(gpu, w, x, h, rows, 0);
  for (let i = 0; i < 12; i++) {
    for (let j = 0; j < 3; j++) matmul(gpu, h, w.hw[i * 3 + j], projected[j], rows, 768, 768);
    for (const image of bySize) attend(gpu, w, projected, merged, i, image);
    matmul(gpu, merged, w.proj[i], mix, rows, 768, 768);
    normalize(gpu, w, x, h, rows, i * 2 + 1, mix, w.proj_b[i]);
    matmul(gpu, h, w.fc1[i], fc, rows, 3072, 768);
    gelu(gpu, fc, w.fc1_b[i], rows);
    matmul(gpu, fc, w.fc2[i], mix, rows, 768, 3072);
    normalize(gpu, w, x, h, rows, i * 2 + 2, mix, w.fc2_b[i]);
  }
  matmul(gpu, h, w.m1[0], fc, rows / 4, 3072, 3072);
  gelu(gpu, fc, w.m1_b[0], rows / 4, true);
  matmul(gpu, fc, w.m2[0], mix, rows / 4, 1024, 3072);
  const tokens = images.map(({ name, table, start }) => {
    const n = table.count / 4;
    const buffer = gpu.temp(name, n * 1024 * 4);
    gpu.dispatch('Vision tokens', [n], { mix, bias: w.m2_b[0] }, { tokens: [buffer, 'vec4f'] }, 256, `
      tokens[id.x] = vec4f(mix[id.x + ${start * 64}u] + bias[lane]);
    `);
    return { gpuBuffer: buffer, dims: [1, n, 1024] };
  });
  gpu.visualPlan = { shape, tokens, commands: gpu.recording };
  gpu.recording = null;
  return tokens;
}

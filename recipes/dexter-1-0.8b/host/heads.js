export function selectPointer(heat, pos, size, mask) {
  const full = [], crop = [];
  const low = [Infinity, Infinity], high = [-Infinity, -Infinity];
  const f = Math.fround;
  for (let i = 0; i < heat.length; i++) {
    if (size[2 * i] <= 0 || size[2 * i + 1] <= 0) {
      heat[i] = -1e30;
    } else if (mask[i]) {
      crop.push(i);
      for (let axis = 0; axis < 2; axis++) {
        const j = 2 * i + axis;
        low[axis] = Math.min(low[axis], f(pos[j] - size[j] / 2));
        high[axis] = Math.max(high[axis], f(pos[j] + size[j] / 2));
      }
    } else {
      full.push(i);
    }
  }
  const axes = [0, 1];
  const near = (i, j) => axes.every(a => Math.abs(f(pos[2 * i + a] - pos[2 * j + a])) <= f(1.5 * size[2 * j + a]));
  const peak = ids => ids.reduce((best, i) => heat[i] > heat[best] ? i : best);
  const centre = peak(full);
  const covered = axes.every(a => low[a] <= pos[2 * centre + a] && pos[2 * centre + a] < high[a]);
  const nearby = covered ? crop.filter(i => near(i, centre)) : [];
  const ids = nearby.length ? nearby : full;
  const best = peak(ids);
  let x = 0, y = 0, total = 0;
  for (const i of ids) {
    if (!near(i, best) || !axes.every(a => size[2 * i + a] === size[2 * best + a])) continue;
    const weight = Math.exp(heat[i] - heat[best]);
    x += pos[2 * i] * weight;
    y += pos[2 * i + 1] * weight;
    total += weight;
  }
  return [x / total, y / total];
}

function project(gpu, normalized, weight, bias, output, rows, position) {
  const inputs = { normalized: [normalized, 'vec4f'], weight: [weight, 'vec4f'], bias: [bias, 'vec4f'] };
  if (position) inputs.pos = [position, 'vec2f'];
  gpu.dispatch('Pointer projection', [64, rows], inputs, { output: [output, 'vec4f'] }, 32, `
    let row = group.y;
    var acc = vec4f();
    for (var j = lane; j < 256; j += 32) {
      let x = normalized[row * 256 + j];
      for (var i = 0u; i < 4; i++) {
        acc += x[i] * weight[(4 * j + i) * 64 + group.x];
      }
    }
    let y = subgroupAdd(acc);
    if (lane == 0) {
      var z = y + bias[group.x];
      ${position ? `
        z += pos[row].x * weight[1024 * 64 + group.x];
        z += pos[row].y * weight[1025 * 64 + group.x];
      ` : ''}
      output[row * 64 + group.x] = z;
    }
  `);
}

export async function heads(gpu, w, h, feeds) {
  const m = feeds.real;
  const prompt = feeds.prompt_mask[0].indexOf(0);
  const pos = gpu.temp('pos', m * 8, feeds.image_positions[0]);
  const normalized = gpu.temp('headNorm', (m + 2) * 4096);
  const keys = gpu.temp('headKeys', m * 1024);
  const queries = gpu.temp('prompt', (prompt + 1) * 1024);
  const query = gpu.temp('query', 1024);
  const result = gpu.temp('result', (m + 10) * 4);
  gpu.dispatch('Normalize head inputs', [m + 1], { h }, { normalized: [normalized, 'vec4f'] }, 32, `
    let action = group.x == ${m}u;
    let base = select(group.x, ${m - 2}u, action) * 256;
    let n = select(256u, 512u, action);
    var sum = 0.0;
    var sq = 0.0;
    for (var i = lane; i < n; i += 32) {
      let x = vec4f(h[base + i]);
      sum += dot(x, vec4f(1));
      sq += dot(x, x);
    }
    let mean = subgroupAdd(sum) / f32(n * 4);
    let inv = inverseSqrt(max(0.0, subgroupAdd(sq) / f32(n * 4) - mean * mean) + 1e-5);
    for (var i = lane; i < n; i += 32) {
      normalized[group.x * 256 + i] = (vec4f(h[base + i]) - mean) * inv;
    }
  `);
  project(gpu, normalized, w.key[0], w.key_bias[0], keys, m, pos);
  project(gpu, normalized, w.prompt[0], w.prompt_bias[0], queries, prompt);
  gpu.dispatch('Action query', [256], {
    normalized: [normalized, 'vec4f'], weight: [w.query_weight[0], 'vec4f'], bias: [w.query_bias[0], 'f32'],
  }, { query: [query, 'f32'] }, 32, `
    var sum = 0.0;
    for (var i = lane; i < 512; i += 32) {
      sum += dot(normalized[${m * 256}u + i], weight[group.x * 512 + i]);
    }
    let y = subgroupAdd(sum);
    if (lane == 0) { query[group.x] = y + bias[group.x]; }
  `);
  gpu.dispatch('Heatmap', [m], {
    keys: [keys, 'vec4f'], query: [query, 'vec4f'], queries: [queries, 'vec4f'],
  }, { result: [result, 'f32'] }, 32, `
    let k0 = keys[group.x * 64 + lane];
    let k1 = keys[group.x * 64 + lane + 32];
    var top = subgroupAdd(dot(k0, query[lane]) + dot(k1, query[lane + 32])) / 16.0;
    var sum = 1.0;
    for (var i = 0u; i < ${prompt}u; i++) {
      let base = i * 64 + lane;
      let y = subgroupAdd(dot(k0, queries[base]) + dot(k1, queries[base + 32])) / 16.0;
      let next = max(top, y);
      sum = sum * exp(top - next) + exp(y - next);
      top = next;
    }
    if (lane == 0) { result[group.x] = top + log(sum); }
  `);
  for (const [name, rows, offset, start] of [['status', 3, 0, m - 4], ['gesture', 7, 3, m - 2]]) {
    gpu.dispatch(name, [rows], {
      h, weight: [w[name + '_weight'][0], 'vec4f'], bias: [w[name + '_bias'][0], 'f32'],
    }, { result: [result, 'f32'] }, 32, `
      var sum = 0.0;
      for (var i = lane; i < 512; i += 32) {
        sum += dot(vec4f(h[${start * 256}u + i]), weight[group.x * 512 + i]);
      }
      let y = subgroupAdd(sum);
      if (lane == 0) { result[${m + offset}u + group.x] = y + bias[group.x]; }
    `);
  }
  const data = await gpu.read(result, m + 10);
  if (!data.every(Number.isFinite)) throw new Error('Non-finite Dexter output');
  const heatmap = data.subarray(0, m);
  const xy = selectPointer(heatmap, feeds.image_positions[0], feeds.image_sizes[0], feeds.crop_mask[0]);
  return { pointer: xy, status: data.subarray(m, m + 3), gesture: data.subarray(m + 3), heatmap };
}

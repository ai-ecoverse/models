async function frame(base, index, slot, pixels) {
  const res = await fetch(`${base}case_${index}_frame${slot}.bin`);
  if (!res.ok) throw new Error(`Missing frame ${slot} for case ${index}`);
  const rgb = new Uint8Array(await res.arrayBuffer());
  if (rgb.length !== pixels * 3) throw new Error('Invalid RGB fixture');
  const rgba = new Uint8Array(pixels * 4);
  for (let i = 0; i < pixels; i++) {
    rgba[4 * i] = rgb[3 * i];
    rgba[4 * i + 1] = rgb[3 * i + 1];
    rgba[4 * i + 2] = rgb[3 * i + 2];
    rgba[4 * i + 3] = 255;
  }
  return rgba;
}

export async function checkWebGPU(model, base) {
  const cases = await (await fetch(base + 'cases.json')).json();
  if (cases.length !== 8) throw new Error('Expected all eight Dexter fixtures');
  let first;
  const rows = [];
  for (const [index, c] of cases.entries()) {
    if (c.case !== index) throw new Error('Unexpected Dexter fixture order');
    const frames = await Promise.all([0, 1].map(k => frame(base, index, k, c.width * c.height)));
    const input = { ...c, frames };
    first ??= input;
    const prediction = await model.predict(input);
    const error = Math.max(...[c.width, c.height].map((size, i) => size * Math.abs(prediction.pointer[i] - c.pointer[i])));
    const status = prediction.status.indexOf(Math.max(...prediction.status));
    const passed = error <= 3 && status === c.status && prediction.gesture === c.gesture;
    rows.push({ case: index, pointer_px: error, status, gesture: prediction.gesture, passed });
  }
  if (!rows.every(r => r.passed)) throw new Error(`WebGPU parity failed ${JSON.stringify(rows)}`);
  await model.predict(first);
  const times = [];
  for (let i = 0; i < 15; i++) {
    const start = performance.now();
    await model.predict(first);
    times.push(performance.now() - start);
  }
  return { rows, times, median_ms: [...times].sort((a, b) => a - b)[7] };
}

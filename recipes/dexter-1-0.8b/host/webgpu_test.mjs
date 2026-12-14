import assert from 'node:assert/strict';
import { selectPointer } from './heads.js';
import { DexterWebGPU } from './webgpu.js';
import { checkWebGPU } from './webgpu_check.js';

const heat = Float32Array.of(0, 1, 1, 2, 20, 100);
const pos = Float32Array.of(0.1, 0.1, 0.5, 0.5, 0.6, 0.5, 0.5, 0.5, 0.7, 0.5, 0, 0);
const sizes = Float32Array.of(0.1, 0.1, 0.1, 0.1, 0.1, 0.1, 0.02, 0.02, 0.02, 0.02, 0, 0);
const mask = Uint8Array.of(0, 0, 0, 1, 1, 0);
assert.deepEqual(selectPointer(heat, pos, sizes, mask), [0.5, 0.5]);
assert.ok(heat[5] < -1e20);
pos[6] = 0.52;
const [x, y] = selectPointer(heat, pos, sizes, mask);
assert.ok(Math.abs(x - 0.55) < 1e-6);
assert.equal(y, 0.5);
const model = new DexterWebGPU({ device: { limits: { maxStorageBufferBindingSize: 1 << 27 } } });
await assert.rejects(model.predict({ width: 1280, height: 800, frames: [] }), /RGBA/);

const fixtures = Array.from({ length: 8 }, (_, i) => ({
  case: i, width: 16, height: 8, pointer: [0.25, 0.5], gesture: 2, status: 0,
}));
const original = globalThis.fetch;
globalThis.fetch = async path => path === 'cases.json' ? Response.json(fixtures) : new Response(new Uint8Array(16 * 8 * 3));
try {
  const mock = {
    async predict({ frames }) {
      assert.equal(frames.length, 2);
      assert.equal(frames[0][3], 255);
      return { pointer: [0.25, 0.5], gesture: 2, status: [1, 0, 0] };
    },
  };
  fixtures[7].pointer[0] += 3 / 16;
  const { rows, times } = await checkWebGPU(mock, '');
  assert.equal(rows[7].pointer_px, 3);
  assert.equal(times.length, 15);
  for (const change of [{ pointer: [0.5, 0.5] }, { gesture: 1 }, { status: 2 }]) {
    const saved = fixtures[3];
    fixtures[3] = { ...saved, ...change };
    await assert.rejects(checkWebGPU(mock, ''), /parity failed/);
    fixtures[3] = saved;
  }
  fixtures.pop();
  await assert.rejects(checkWebGPU(mock, ''), /eight/);
} finally {
  globalThis.fetch = original;
}

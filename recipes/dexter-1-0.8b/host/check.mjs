import { readFileSync, writeFileSync } from 'node:fs';
import { join } from 'node:path';
import { Tokenizer } from '@huggingface/tokenizers';
import { DexterHost, visionTables } from './dexter.js';

const [, , fixtureDir, processorDir, outDir] = process.argv;
const read = (p) => JSON.parse(readFileSync(p, 'utf8'));
const tokenizer = new Tokenizer(read(join(processorDir, 'tokenizer.json')), read(join(processorDir, 'tokenizer_config.json')));
const host = new DexterHost(tokenizer);
const save = (name, arr) => writeFileSync(join(outDir, name), Buffer.from(arr.buffer, arr.byteOffset, arr.byteLength));
for (const c of read(join(fixtureDir, 'cases.json'))) {
  const frames = [0, 1].map((k) => new Uint8Array(readFileSync(join(fixtureDir, `case_${c.case}_frame${k}.bin`))));
  const cursor = c.states[c.states.length - 1].slice(0, 2);
  const t0 = performance.now();
  const img = host.prepareImages(frames, c.width, c.height, cursor);
  const t1 = performance.now();
  const px = host.preparePixels(c.width, c.height, cursor);
  const promptIds = host.promptIds(c.task, c.width, c.height);
  const layout = host.layout({ promptIds, frameTokens: px.frameTokens, foveaTokens: px.foveaTokens, foveaBox: px.foveaBox, states: c.states, times: c.times });
  const projection = host.projection(c.states, c.width, c.height);
  const t2 = performance.now();
  save(`js_${c.case}_frame.bin`, img.frame.data);
  save(`js_${c.case}_fovea.bin`, img.fovea.data);
  save(`js_${c.case}_resize_w.bin`, px.resizeW[0]);
  save(`js_${c.case}_resize_h.bin`, px.resizeH[0]);
  for (const [n, [gh, gw]] of [['frame', px.frameGrid], ['fovea', px.foveaGrid]]) {
    const tb = visionTables(gh, gw);
    save(`js_${c.case}_${n}_pos_index.bin`, tb.posIndex);
    save(`js_${c.case}_${n}_pos_weight.bin`, tb.posWeight);
    save(`js_${c.case}_${n}_cos.bin`, tb.cos);
    save(`js_${c.case}_${n}_sin.bin`, tb.sin);
  }
  writeFileSync(join(outDir, `js_${c.case}.json`), JSON.stringify({
    frame_grid: img.frame.grid, fovea_box: px.foveaBox, fovea_origin: Array.from(px.origin, Number), resize_w_shape: px.resizeW[1], resize_h_shape: px.resizeH[1],
    token_ids: layout.tokenIds, segment: layout.segment, index: layout.index, positions: layout.pos,
    image_positions: layout.imagePositions, image_sizes: layout.imageSizes, prompt_length: layout.promptLength,
    projection: Array.from(projection), cpu_images_ms: t1 - t0, layout_ms: t2 - t1,
  }));
  console.log(`case ${c.case}: ${layout.segment.length} tokens, CPU image path ${(t1 - t0).toFixed(1)} ms, layout ${(t2 - t1).toFixed(1)} ms`);
}

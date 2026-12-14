import assert from 'node:assert/strict';
import { DexterHost, Player } from './dexter.js';

function mouse() {
  const events = [];
  const m = { width: 1280, height: 800, x: 0, y: 0, events };
  m.move = (x, y) => { m.x = x; m.y = y; };
  for (const name of ['leftDown', 'leftUp', 'rightDown', 'rightUp']) m[name] = () => events.push(name);
  m.wheel = (ticks) => events.push(`wheel ${ticks}`);
  m.position = () => ({ x: m.x, y: m.y });
  return m;
}

const host = new DexterHost(null);
const idle = Array.from({ length: 60 }, () => [0.5, 0.5, 0, 0, 0]);
const rows = (gesture) => {
  const logits = Array(7).fill(-5);
  logits[gesture] = 5;
  return host.decide([0.25, 0.5], [5, -5, -5], logits, idle).rows;
};

const cases = [
  ['click', 2, ['leftDown', 'leftUp']],
  ['double click', 3, ['leftDown', 'leftUp', 'leftDown', 'leftUp']],
  ['right click', 4, ['rightDown', 'rightUp']],
  ['scroll down', 6, ['wheel -1']],
];
for (const [name, gesture, want] of cases) {
  for (const late of [false, true]) {
    const m = mouse();
    const p = new Player(m);
    for (let f = 0; f <= 10; f++) p.tick(f);
    if (late) p.takeStep(rows(gesture), 8, 10);
    else p.takeStep(rows(gesture), 8, 11);
    for (let f = 11; f <= 16; f++) p.tick(f);
    assert.deepEqual(m.events, want, `${name}, step taken ${late ? 'after' : 'before'} its frame was ticked`);
    assert.equal(m.x, 320);
    assert.equal(m.y, 400);
  }
}
{
  const m = mouse();
  const p = new Player(m);
  for (let f = 0; f <= 10; f++) p.tick(f);
  p.takeStep(rows(2), 10, 10);
  assert.equal(p.steps[p.steps.length - 1].start, 11, 'a fast answer starts on the next unplayed frame, as in the authors\' StepPlayer');
  assert.equal(p.requestAfter, 13, 'the next request comes rows - action_offset frames after the start');
  p.tick(11);
  assert.deepEqual(m.events, ['leftDown']);
}
console.log(`player: ${cases.length * 2} scheduling cases play every row`);

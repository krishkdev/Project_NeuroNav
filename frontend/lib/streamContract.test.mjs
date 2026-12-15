// Run with `npm test` (Node >= 22.18 strips the TypeScript types).
import { test } from 'node:test';
import assert from 'node:assert/strict';
import { readFileSync } from 'node:fs';
import * as c from './streamContract.ts';

const contract = JSON.parse(readFileSync(new URL('../../contracts/stream_contract.json', import.meta.url), 'utf8'));

const grid = () => Array.from({ length: 32 }, () => Array(32).fill(0.5));
const frame = (over = {}) => ({
  type: 'frame', source: 'unspecified', timestamp: 0.1, progress: 0.2, heatmap: grid(),
  hotspot: { row: 3, col: 4, intensity: 2.5 },
  guidance: { status: 'ADJUSTING', offset_row: 0.5, offset_col: -1, confidence: 0.3, direction: 'UP' },
  ...over,
});

test('frontend constants match the shared contract', () => {
  assert.equal(c.CONTRACT_VERSION, contract.version);
  assert.equal(c.GRID_SIZE, contract.grid_size);
  assert.deepEqual([...c.SOURCES], contract.sources);
  assert.deepEqual([...c.GUIDANCE_STATUS], contract.guidance_status);
  assert.deepEqual([...c.CLIENT_ACTIONS], contract.client_actions);
  assert.deepEqual(c.MESSAGES, contract.messages);
  assert.deepEqual(c.NESTED, contract.nested);
  assert.deepEqual(Object.keys(c.SOURCE_LABEL).sort(), [...contract.sources].sort());
});

test('accepts a valid frame and stream_started', () => {
  assert.equal(c.parseServerMessage(frame()).type, 'frame');
  for (const source of contract.sources) {
    const msg = { type: 'stream_started', source, difficulty: 'medium', n_samples: 10, duration_seconds: 0.02 };
    assert.equal(c.parseServerMessage(msg).source, source);
  }
});

test('ignores message types outside the contract', () => {
  assert.equal(c.parseServerMessage({ type: 'stream_paused' }), null);
});

test('rejects frames that break the contract', () => {
  const bad = [
    frame({ source: undefined }),
    frame({ source: 'parquet' }),
    frame({ heatmap: grid().slice(1) }),
    frame({ heatmap: grid().map((r, i) => (i ? r : [...r.slice(1), NaN])) }),
    frame({ guidance: { status: 'ADJUSTING', offset_row: 0, offset_col: Infinity, confidence: 0 } }),
    frame({ guidance: { status: 'MOVING', offset_row: 0, offset_col: 0, confidence: 0 } }),
    frame({ hotspot: { row: 1, col: 1 } }),
    { foo: 1 },
  ];
  for (const msg of bad) assert.throws(() => c.parseServerMessage(msg));
});

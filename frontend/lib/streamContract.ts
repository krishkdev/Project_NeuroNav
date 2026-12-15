// Frontend side of contracts/stream_contract.json. streamContract.test.mjs
// fails if these constants drift from that file.
export const CONTRACT_VERSION = 1;
export const GRID_SIZE = 32;
export const SOURCES = ['recorded', 'synthetic', 'unspecified'] as const;
export const GUIDANCE_STATUS = ['SEARCHING', 'ADJUSTING', 'LOCKED'] as const;
export const CLIENT_ACTIONS = ['start', 'stop', 'pause', 'resume', 'reset'] as const;

type Kind = 'string' | 'number' | 'object' | 'grid' | 'source' | 'status';

export const MESSAGES: Record<string, Record<string, Kind>> = {
  connected: { contract_version: 'number', config: 'object' },
  stream_started: { source: 'source', difficulty: 'string', n_samples: 'number', duration_seconds: 'number' },
  frame: { source: 'source', timestamp: 'number', progress: 'number', heatmap: 'grid', hotspot: 'object', guidance: 'object' },
  stream_complete: { total_frames: 'number' },
  error: { message: 'string' },
};

export const NESTED: Record<string, Record<string, Kind>> = {
  hotspot: { row: 'number', col: 'number', intensity: 'number' },
  guidance: { status: 'status', offset_row: 'number', offset_col: 'number', confidence: 'number' },
};

export type DataSource = (typeof SOURCES)[number];
export type GuidanceStatus = (typeof GUIDANCE_STATUS)[number];

export type FrameMessage = {
  type: 'frame';
  source: DataSource;
  timestamp: number;
  progress: number;
  heatmap: number[][];
  hotspot: { row: number; col: number; intensity: number };
  guidance: { status: GuidanceStatus; offset_row: number; offset_col: number; confidence: number };
};

export type ServerMessage =
  | FrameMessage
  | { type: 'connected'; contract_version: number; config: Record<string, unknown> }
  | { type: 'stream_started'; source: DataSource; difficulty: string; n_samples: number; duration_seconds: number }
  | { type: 'stream_complete'; total_frames: number }
  | { type: 'error'; message: string };

const isObject = (v: unknown): v is Record<string, unknown> =>
  typeof v === 'object' && v !== null && !Array.isArray(v);
const isFinite = (v: unknown) => typeof v === 'number' && Number.isFinite(v);

function matches(kind: Kind, v: unknown): boolean {
  switch (kind) {
    case 'string': return typeof v === 'string';
    case 'number': return isFinite(v);
    case 'object': return isObject(v);
    case 'source': return (SOURCES as readonly unknown[]).includes(v);
    case 'status': return (GUIDANCE_STATUS as readonly unknown[]).includes(v);
    case 'grid': return Array.isArray(v) && v.length === GRID_SIZE &&
      v.every(row => Array.isArray(row) && row.length === GRID_SIZE && row.every(isFinite));
  }
}

/** Returns the message if it is a known type that satisfies the contract.
 *  Returns null for unknown types (e.g. info, stream_paused) and throws on a
 *  known type with missing or malformed fields. */
export function parseServerMessage(raw: unknown): ServerMessage | null {
  if (!isObject(raw) || typeof raw.type !== 'string') throw new Error('Message without type');
  const fields = MESSAGES[raw.type];
  if (!fields) return null;
  for (const [name, kind] of Object.entries(fields)) {
    if (!matches(kind, raw[name])) throw new Error(`${raw.type}.${name} is not a valid ${kind}`);
    const nested = NESTED[name];
    if (!nested) continue;
    const value = raw[name] as Record<string, unknown>;
    for (const [sub, subKind] of Object.entries(nested)) {
      if (!matches(subKind, value[sub])) throw new Error(`${name}.${sub} is not a valid ${subKind}`);
    }
  }
  return raw as unknown as ServerMessage;
}

export const SOURCE_LABEL: Record<DataSource, string> = {
  recorded: 'Recorded data replay',
  synthetic: 'Synthetic data replay',
  unspecified: 'Replay · provenance unspecified',
};

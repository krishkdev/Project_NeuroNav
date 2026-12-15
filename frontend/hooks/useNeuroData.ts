import { useState, useEffect } from 'react';
import { parseServerMessage, SOURCE_LABEL, type DataSource } from '@/lib/streamContract';

export const simulated = process.env.NEXT_PUBLIC_SIMULATE === 'true';

export type NeuroState = {
  vx: number;
  vy: number;
  locked: boolean;
  heatmap: number[][];
  status: 'SEARCHING' | 'ADJUSTING' | 'LOCKED';
};

/** Where the displayed signals come from. "browser-simulation" is generated in
 *  the page; the others are reported by the backend for a dataset replay. */
export type SignalSource = DataSource | 'browser-simulation';

export const sourceLabel = (source: SignalSource | null) =>
  source === 'browser-simulation' ? 'Browser simulation · generated signals'
    : source ? SOURCE_LABEL[source] : 'No data source';

const empty: NeuroState = { vx: 0, vy: 0, locked: false, heatmap: [], status: 'SEARCHING' };

export const useNeuroData = () => {
  const [data, setData] = useState(empty);
  const [isConnected, setConnected] = useState(false);
  const [isLoading, setLoading] = useState(!simulated);
  const [error, setError] = useState<string | null>(null);
  const [source, setSource] = useState<SignalSource | null>(simulated ? 'browser-simulation' : null);

  useEffect(() => {
    let active = true;
    if (simulated) {
      let tick = 0;
      const id = setInterval(() => {
        const vx = Math.sin(tick / 20), vy = Math.cos(tick / 20);
        tick++;
        const heatmap = Array.from({length: 32}, (_, r) =>
          Array.from({length: 32}, (_, c) =>
            5 * Math.exp(-((r-16-10*vy)**2 + (c-16-10*vx)**2) / 16)));
        setData({vx, vy, heatmap, locked: false, status: 'ADJUSTING'});
      }, 100);
      return () => clearInterval(id);
    }
    const ws = new WebSocket(process.env.NEXT_PUBLIC_STREAM_URL || 'ws://localhost:8000/ws/stream');
    const finish = (message: string) => {
      if (!active) return;
      active = false;
      setConnected(false);
      setLoading(false);
      setData(empty);
      setError(message);
      ws.close();
    };
    const timer = setTimeout(() => finish('No replay frames received'), 30000);
    ws.onopen = () => ws.send(JSON.stringify({
      action: 'start', difficulty: process.env.NEXT_PUBLIC_DIFFICULTY || 'medium',
    }));
    ws.onmessage = ({data}) => {
      if (!active) return;
      let msg;
      try {
        msg = parseServerMessage(JSON.parse(data));
      } catch {
        return finish('Invalid replay message');
      }
      if (!msg) return;
      if (msg.type === 'error') return finish('Replay failed. Check dataset availability.');
      if (msg.type === 'stream_complete') return finish('Replay complete');
      if (msg.type === 'stream_started') return setSource(msg.source);
      if (msg.type !== 'frame') return;
      clearTimeout(timer);
      const {offset_row: vy, offset_col: vx, status} = msg.guidance;
      setSource(msg.source);
      setData({vx, vy, status, locked: status === 'LOCKED', heatmap: msg.heatmap});
      setConnected(true);
      setLoading(false);
    };
    ws.onerror = ws.onclose = () => finish('Stream disconnected');
    return () => { active = false; clearTimeout(timer); ws.close(); };
  }, []);

  return { data, isConnected, isLoading, error, source };
};

import { useState, useEffect } from 'react';
export const simulated = process.env.NEXT_PUBLIC_SIMULATE === 'true';

export type NeuroState = {
  vx: number;
  vy: number;
  locked: boolean;
  heatmap: number[][];
  status: 'SEARCHING' | 'ADJUSTING' | 'LOCKED';
};

const empty: NeuroState = { vx: 0, vy: 0, locked: false, heatmap: [], status: 'SEARCHING' };

export const useNeuroData = () => {
  const [data, setData] = useState(empty);
  const [isConnected, setConnected] = useState(false);
  const [isLoading, setLoading] = useState(true);
  const [error, setError] = useState<string | null>(null);

  useEffect(() => {
    let active = true;
    if (simulated) {
      setLoading(false);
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
      try {
        const frame = JSON.parse(data);
        if (frame.type === 'error') return finish('Replay failed. Check dataset availability.');
        if (frame.type === 'stream_complete') return finish('Replay complete');
        if (frame.type !== 'frame') return;
        const {offset_row: vy, offset_col: vx, status} = frame.guidance;
        const {heatmap} = frame;
        if (![vx, vy].every(Number.isFinite) ||
            !['ADJUSTING', 'LOCKED', 'SEARCHING'].includes(status) ||
            !Array.isArray(heatmap) || heatmap.length !== 32 ||
            !heatmap.every(row => Array.isArray(row) && row.length === 32 && row.every(Number.isFinite))) {
          return finish('Invalid replay frame');
        }
        clearTimeout(timer);
        const locked = status === 'LOCKED';
        setData({vx, vy, status, locked, heatmap});
        setConnected(true);
        setLoading(false);
      } catch {
        finish('Invalid replay frame');
      }
    };
    ws.onerror = ws.onclose = () => finish('Stream disconnected');
    return () => { active = false; clearTimeout(timer); ws.close(); };
  }, []);

  return { data, isConnected, isLoading, error };
};

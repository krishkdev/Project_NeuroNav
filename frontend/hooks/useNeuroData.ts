// hooks/useNeuroData.ts
import { useState, useEffect } from 'react';
import { playSound } from '@/utils/audio';

export type NeuroState = {
  vx: number;
  vy: number;
  locked: boolean;
  signal: number[];
  status: 'SEARCHING' | 'LOCKING' | 'LOCKED';
};

export const useNeuroData = () => {
  const [data, setData] = useState<NeuroState>({
    vx: 0, vy: 0, locked: false, signal: [0,0,0,0,0], status: 'SEARCHING'
  });
  
  const [isConnected, setIsConnected] = useState(false);
  const [isLoading, setIsLoading] = useState(true); // Loading State
  const [error, setError] = useState<string | null>(null); // Error State

  useEffect(() => {
    let ws: WebSocket | null = null;
    let demoInterval: any = null;

    const connect = () => {
      setIsLoading(true);
      setError(null);
      
      ws = new WebSocket('ws://localhost:8000/FORCE_DEMO_MODE');

      ws.onopen = () => {
        console.log('🧠 NeuroNav Connected');
        setIsConnected(true);
        setIsLoading(false);
        playSound('success'); // Connect sound
      };

      ws.onmessage = (event) => {
        try {
          const parsed = JSON.parse(event.data);
          
          // Sound trigger on LOCK logic
          if (parsed.locked && !data.locked) {
            playSound('success');
          }

          setData({
            vx: parsed.vx || 0,
            vy: parsed.vy || 0,
            locked: parsed.locked || false,
            signal: parsed.power_bands || [20, 45, 30, 80, 50],
            status: parsed.locked ? 'LOCKED' : (Math.abs(parsed.vx) > 0.5 ? 'LOCKING' : 'SEARCHING')
          });
        } catch (e) {
          console.error("Parse Error");
        }
      };

      ws.onerror = () => {
        console.warn("⚠️ Connection Failed. Switching to DEMO.");
        setError("Connection lost. Reverting to Simulation Mode.");
        setIsConnected(false);
        setIsLoading(false);
        playSound('error'); // Error sound

        // Start Demo Mode
        if (!demoInterval) {
          demoInterval = setInterval(() => {
            const time = Date.now() / 1000;
            const isLocked = Math.sin(time) > 0.8;
            
            // Play sound once when locking in demo mode
            if(isLocked) { 
                // Simple debounce logic required in real app, but ok for hackathon
            }

            setData({
              vx: Math.sin(time),
              vy: Math.cos(time),
              locked: isLocked,
              signal: [40 + 20*Math.sin(time), 60, 80, 30, 90],
              status: isLocked ? 'LOCKED' : 'SEARCHING'
            });
          }, 16);
        }
      };

      ws.onclose = () => {
        setIsConnected(false);
      };
    };

    // Initial connection delay to show loading screen (UX)
    setTimeout(connect, 1500);

    return () => {
      ws?.close();
      if (demoInterval) clearInterval(demoInterval);
    };
  }, []); // Empty dependency array

  return { data, isConnected, isLoading, error };
};
import React, { useEffect, useState, useMemo } from 'react';

interface HeatmapProps {
  vx: number;
  vy: number;
  locked: boolean;
}

export const NeuralHeatmap: React.FC<HeatmapProps> = ({ vx, vy, locked }) => {
  // 8x8 Grid (64 cells)
  const gridSize = 8;
  
  // Fake "Noise" state to make the heatmap look alive (breathing effect)
  const [noiseOffset, setNoiseOffset] = useState(0);

  useEffect(() => {
    const interval = setInterval(() => {
      setNoiseOffset(prev => (prev + 1) % 100);
    }, 100);
    return () => clearInterval(interval);
  }, []);

  // Calculate Heatmap Cells based on Arrow Position (vx, vy)
  const cells = useMemo(() => {
    // Map vx/vy (-1 to 1) to Grid Coordinates (0 to 7)
    // vx = -1 (Left) -> col 0
    // vx = 1 (Right) -> col 7
    
    // Normalizing coordinates to grid space
    const targetCol = ((vx + 1) / 2) * (gridSize - 1);
    const targetRow = ((vy + 1) / 2) * (gridSize - 1);

    return Array.from({ length: gridSize * gridSize }).map((_, i) => {
      const row = Math.floor(i / gridSize);
      const col = i % gridSize;

      // Distance from the "Target" (Calculated based on deviation)
      const dist = Math.sqrt((row - targetRow) ** 2 + (col - targetCol) ** 2);
      
      // Heat Formula: Closer = Hotter (Higher Value)
      let heat = Math.max(0, 1 - dist / 2.5); 
      
      // Random sparkle effect for realism (Neural noise)
      if (Math.random() > 0.92) heat += 0.15;

      return heat;
    });
  }, [vx, vy, noiseOffset]);

  return (
    <div className="w-full h-full flex flex-col">
      {/* Header */}
      <div className="flex justify-between items-center mb-3">
        <h3 className="text-gray-400 text-xs font-mono uppercase tracking-widest">STN Cortex Map</h3>
        {locked && <span className="text-xs text-green-500 font-bold animate-pulse">● TARGET LOCKED</span>}
      </div>

      {/* Main Visualization Box */}
      <div className="flex-1 relative border border-gray-800 bg-black rounded-xl overflow-hidden shadow-inner">
        
        {/* Layer 1: The Thermal Grid */}
        <div className="grid grid-cols-8 grid-rows-8 w-full h-full gap-[1px] bg-gray-900/50">
          {cells.map((heat, i) => (
            <div 
              key={i}
              className="w-full h-full transition-colors duration-300 ease-in-out"
              style={{
                backgroundColor: locked 
                  ? `rgba(34, 197, 94, ${heat})` // Green Palette when Locked
                  : `rgba(239, 68, 68, ${heat * 0.9 + 0.05})` // Red/Orange Palette normally
              }}
            />
          ))}
        </div>

        {/* Layer 2: Grid Lines Overlay (Scanner Look) */}
        <div className="absolute inset-0 grid grid-cols-8 grid-rows-8 pointer-events-none opacity-20">
             {Array.from({ length: 64 }).map((_, i) => (
                 <div key={i} className="border border-white/10 w-full h-full"></div>
             ))}
        </div>
        
        {/* Layer 3: THE CROSSHAIR & PROBE TIP (Surgeon's View) */}
        <div className="absolute inset-0 flex items-center justify-center pointer-events-none">
            {/* Vertical Line */}
            <div className="w-[1px] h-full bg-white/30"></div>
            {/* Horizontal Line */}
            <div className="h-[1px] w-full bg-white/30 absolute"></div>
            
            {/* The DOT (Represents the physical Pen/Probe Tip) */}
            <div className={`w-2 h-2 rounded-full absolute transition-all duration-300 ${
                locked 
                ? 'bg-green-400 shadow-[0_0_15px_rgba(74,222,128,1)] scale-150' // Glows Green on Lock
                : 'bg-white shadow-[0_0_8px_rgba(255,255,255,0.9)]' // White Dot normally
            }`} />
        </div>

        {/* Scan Line Animation (Optional Cool Effect) */}
        <div className="absolute inset-0 bg-gradient-to-b from-transparent via-white/5 to-transparent h-[20%] w-full animate-scan pointer-events-none"></div>
      </div>
      
      {/* Legend / Axis Labels */}
      <div className="flex justify-between mt-2 px-1 text-[9px] text-gray-600 font-mono">
        <span>ANT (Anterior)</span>
        <span>POS (Posterior)</span>
      </div>
    </div>
  );
};
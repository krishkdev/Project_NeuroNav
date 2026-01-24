import React from 'react';

export const SignalGraph = ({ data }: { data: number[] }) => {
  // Safety check: Agar data undefined aaya to default dikhao taaki graph khali na dikhe
  const safeData = data && data.length > 0 ? data : [10, 30, 15, 50, 20];

  return (
    <div className="w-full h-full flex flex-col min-h-[150px]">
      <div className="flex justify-between items-center mb-4">
        <h3 className="text-gray-400 text-sm font-mono uppercase">Neural Signal (High Gamma)</h3>
        <span className="text-xs text-green-500 animate-pulse">● LIVE</span>
      </div>
      
      {/* Bars Container */}
      <div className="flex-1 flex items-end justify-between gap-3 h-40">
        {safeData.map((val, i) => (
          <div key={i} className="w-full h-full bg-gray-900/50 rounded-md relative flex items-end overflow-hidden">
             {/* The Bar Animation */}
             <div 
                style={{ height: `${Math.min(val, 100)}%` }} 
                className={`w-full transition-all duration-300 ease-out ${
                    val > 75 ? 'bg-red-500 shadow-[0_0_15px_rgba(239,68,68,0.6)]' : 
                    (val > 40 ? 'bg-blue-500 shadow-[0_0_10px_rgba(59,130,246,0.4)]' : 'bg-gray-700')
                }`}
             />
          </div>
        ))}
      </div>
      
      {/* Labels */}
      <div className="flex justify-between mt-2 px-1">
        {safeData.map((_, i) => (
            <span key={i} className="text-[10px] text-gray-600 font-mono">CH{i+1}</span>
        ))}
      </div>
    </div>
  );
};
"use client";
import { useState, useEffect } from 'react';
import { useNeuroData } from "@/hooks/useNeuroData";
import { NeuroCompass } from "@/components/NeuroCompass";
import { NeuralHeatmap } from "@/components/NeuralHeatmap"; // Make sure this component exists
import { playSound } from "@/utils/audio";
import { 
  Activity, 
  Battery, 
  Wifi, 
  AlertTriangle, 
  Loader2, 
  Sun, 
  Moon, 
  Menu 
} from "lucide-react";

export default function Home() {
  const { data, isConnected, isLoading } = useNeuroData();
  const [isDark, setIsDark] = useState(true); // Default to Dark Mode

  // 🔊 Sound Effect Trigger on Status Change
  useEffect(() => {
    if (data.status === 'LOCKED') {
      playSound('success');
    }
  }, [data.status]);

  // 🎨 Dynamic Theme Classes
  const themeClasses = isDark 
    ? "bg-[#09090b] text-white" 
    : "bg-gray-50 text-gray-900";
    
  const cardClasses = isDark
    ? "bg-[#121214] border-gray-800"
    : "bg-white border-gray-200 shadow-xl";

  const headerClasses = isDark
    ? "bg-[#0c0c0e] border-gray-800"
    : "bg-white border-gray-200";

  // ⏳ Loading Screen
  if (isLoading) {
    return (
      <main className="min-h-screen bg-black flex flex-col items-center justify-center text-white">
        <Loader2 className="w-16 h-16 text-blue-500 animate-spin mb-4" />
        <h2 className="text-2xl font-mono tracking-widest animate-pulse">INITIALIZING NEURONAV...</h2>
        <p className="text-gray-500 mt-2 font-mono text-sm">Calibrating Sensors & Establishing Link</p>
      </main>
    );
  }

  return (
    <main className={`min-h-screen overflow-hidden flex flex-col font-sans transition-colors duration-500 ${themeClasses}`}>
      
      {/* ⚠️ ERROR BANNER (If running in Simulation/Demo Mode) */}
      {!isConnected && (
        <div className="bg-red-500/10 border-b border-red-500/20 text-red-500 px-4 py-1 text-center font-mono text-xs flex justify-center items-center gap-2">
            <AlertTriangle size={14} />
            SIMULATION MODE ACTIVE — CHECK BACKEND CONNECTION
        </div>
      )}

      {/* 🟢 HEADER */}
      <header className={`h-16 border-b flex items-center justify-between px-8 transition-colors duration-500 ${headerClasses}`}>
        <div className="flex items-center gap-4">
            <Activity className="text-blue-500 animate-pulse" />
            <h1 className={`text-xl font-bold tracking-wider ${isDark ? 'text-gray-200' : 'text-gray-800'}`}>
              NEURONAV <span className="text-xs text-gray-500 font-normal">SURGICAL ASSIST V2.1</span>
            </h1>
        </div>
        
        <div className="flex items-center gap-6 text-sm font-mono text-gray-400">
            {/* 🌗 Theme Toggle */}
            <button 
              onClick={() => setIsDark(!isDark)}
              className={`p-2 rounded-full transition-colors ${isDark ? 'hover:bg-gray-800 text-yellow-400' : 'hover:bg-gray-100 text-gray-600'}`}
              title="Toggle Theme"
            >
              {isDark ? <Sun size={18} /> : <Moon size={18} />}
            </button>

            {/* Status Icons */}
            <div className={`flex items-center gap-2 ${isConnected ? 'text-green-500' : 'text-orange-500'}`}>
                <Wifi size={18} /> {isConnected ? "ONLINE" : "SIMULATED"}
            </div>
            <div className="flex items-center gap-2">
                <Battery size={18} /> 98%
            </div>
            <Menu className="cursor-pointer hover:opacity-80" />
        </div>
      </header>

      {/* 🖥️ MAIN CONTENT GRID */}
      <div className="flex-1 flex flex-col md:flex-row p-6 gap-6 relative">
        
        {/* 🧭 LEFT PANEL: Compass & Status (Primary View) */}
        <div className={`flex-[2] rounded-3xl border relative flex items-center justify-center transition-all duration-500 ${data.locked ? 'bg-green-500/10 border-green-500/50' : cardClasses}`}>
            
            {/* Huge Status Text for Surgeon visibility at 6ft */}
            <div className="absolute top-8 left-8 z-10">
                <p className="text-gray-500 text-sm font-mono uppercase">Probe Status</p>
                <h2 className={`text-6xl font-black mt-2 tracking-tighter ${data.locked ? 'text-green-500 drop-shadow-lg' : (isDark ? 'text-white' : 'text-gray-900')}`}>
                    {data.status}
                </h2>
                {data.locked && <p className="text-green-500/80 font-mono mt-1 animate-pulse">● TARGET ACQUIRED</p>}
            </div>

            {/* The Rotating Compass Component */}
            <NeuroCompass vx={data.vx} vy={data.vy} locked={data.locked} />
            
            {/* Numerical Metrics (Bottom Center) */}
            <div className="absolute bottom-8 flex gap-12 text-center w-full justify-center opacity-70">
                <div>
                    <p className="text-gray-500 text-xs uppercase mb-1 font-bold">Deviation X</p>
                    <p className={`text-3xl font-mono ${isDark ? 'text-blue-200' : 'text-blue-600'}`}>{data.vx.toFixed(2)}</p>
                </div>
                <div>
                    <p className="text-gray-500 text-xs uppercase mb-1 font-bold">Deviation Y</p>
                    <p className={`text-3xl font-mono ${isDark ? 'text-blue-200' : 'text-blue-600'}`}>{data.vy.toFixed(2)}</p>
                </div>
            </div>
        </div>

        {/* 🔥 RIGHT PANEL: Heatmap & Advisory */}
        <div className="flex-1 flex flex-col gap-6">
            
            {/* Heatmap Section */}
            <div className={`flex-[1.5] rounded-3xl border p-6 flex flex-col transition-colors duration-500 ${cardClasses}`}>
                {/* 8x8 Grid Heatmap synced with Arrow */}
                <NeuralHeatmap vx={data.vx} vy={data.vy} locked={data.locked} />
            </div>

            {/* Surgical Advisory (Clear Instructions) */}
            <div className={`h-40 rounded-3xl border-2 p-6 flex items-center justify-center text-center transition-all duration-300 ${data.locked ? 'bg-green-600 border-green-400 text-white scale-105 shadow-xl' : (isDark ? 'bg-[#1e1e24] border-gray-700' : 'bg-gray-100 border-gray-300')}`}>
                <div>
                    <p className={`text-sm uppercase font-mono mb-2 ${data.locked ? 'text-green-100' : 'text-gray-500'}`}>SURGICAL ADVISORY</p>
                    <p className={`text-3xl font-bold leading-tight ${data.locked ? 'text-white' : 'text-blue-500'}`}>
                        {data.locked ? "HOLD POSITION" : "SCANNING AREA..."}
                    </p>
                </div>
            </div>
            
        </div>
      </div>
    </main>
  );
}
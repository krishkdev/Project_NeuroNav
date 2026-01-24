// components/NeuroCompass.tsx
import React, { useEffect, useRef } from 'react';
import gsap from 'gsap';
import { ArrowUp, Lock, Scan } from 'lucide-react';

interface CompassProps {
  vx: number;
  vy: number;
  locked: boolean;
}

export const NeuroCompass: React.FC<CompassProps> = ({ vx, vy, locked }) => {
  const arrowRef = useRef<HTMLDivElement>(null);
  const ringRef = useRef<HTMLDivElement>(null);

  useEffect(() => {
    // Math to calculate angle from Velocity (Vx, Vy)
    // Vy is inverted in screen coordinates usually
    const angle = Math.atan2(vy, vx) * (180 / Math.PI); 
    
    // Smooth Rotation using GSAP
    gsap.to(arrowRef.current, {
      rotation: angle + 90, // Adjust offset
      duration: 1.2,
      ease: "power2.out"
    });

    // Ring Pulse Effect based on Lock
    if (locked) {
        gsap.to(ringRef.current, { scale: 1.1, borderColor: "#22c55e", duration: 0.2 });
    } else {
        gsap.to(ringRef.current, { scale: 1.0, borderColor: "#3b82f6", duration: 0.2 });
    }

  }, [vx, vy, locked]);

  return (
    <div className="relative flex items-center justify-center w-96 h-96">
      {/* Outer Glow Ring */}
      <div 
        ref={ringRef}
        className={`absolute w-full h-full rounded-full border-8 transition-colors duration-300 ${locked ? 'border-green-500 shadow-[0_0_50px_rgba(34,197,94,0.6)]' : 'border-blue-500/30'}`}
      />
      
      {/* Background Grid */}
      <div className="absolute w-[90%] h-[90%] rounded-full border-2 border-dashed border-gray-700 opacity-50" />
      <div className="absolute w-[60%] h-[60%] rounded-full border border-gray-800 opacity-30" />

      {/* The Arrow */}
      <div ref={arrowRef} className="origin-center transform">
        {locked ? (
            <Lock className="w-32 h-32 text-green-400 animate-pulse" />
        ) : (
            <ArrowUp 
                className="w-48 h-48 text-blue-400 drop-shadow-[0_0_15px_rgba(59,130,246,0.8)]" 
                strokeWidth={2.5}
            />
        )}
      </div>

      {/* Distance Labels (Static for UI feel) */}
      <span className="absolute top-4 text-xs font-mono text-gray-500">ANTERIOR</span>
      <span className="absolute bottom-4 text-xs font-mono text-gray-500">POSTERIOR</span>
      <span className="absolute left-4 text-xs font-mono text-gray-500 -rotate-90">LEFT</span>
      <span className="absolute right-4 text-xs font-mono text-gray-500 rotate-90">RIGHT</span>
    </div>
  );
};
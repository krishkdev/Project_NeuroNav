import { useEffect, useRef } from 'react';

export function NeuralHeatmap({ grid }: { grid: number[][] }) {
  const canvas = useRef<HTMLCanvasElement>(null);
  useEffect(() => {
    const ctx = canvas.current?.getContext('2d');
    if (!ctx) return;
    ctx.clearRect(0, 0, 32, 32);
    grid.forEach((row, y) => row.forEach((z, x) => {
      const intensity = Math.min(1, Math.max(0, z / 5));
      ctx.fillStyle = `hsl(${230 * (1 - intensity)} 85% ${15 + intensity * 45}%)`;
      ctx.fillRect(x, y, 1, 1);
    }));
  }, [grid]);
  return <figure className="h-full text-center">
    <canvas ref={canvas} width={32} height={32} className="mx-auto h-4/5 max-w-full"
      style={{imageRendering: 'pixelated'}} aria-label="High gamma activation grid" />
    <figcaption>High gamma · rolling z-score (0–5)</figcaption>
  </figure>;
}

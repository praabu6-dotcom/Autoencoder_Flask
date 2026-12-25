import { useEffect, useRef } from 'react';
import { Loader2 } from 'lucide-react';
import { renderPixelsToCanvas } from '../lib/canvas';

interface ImagePreviewCardProps {
  title: string;
  subtitle: string;
  pixels: Float32Array | null;
  placeholderText: string;
  isLoading?: boolean;
  accent?: 'neutral' | 'amber' | 'indigo';
  badge?: string;
}

export function ImagePreviewCard({
  title,
  subtitle,
  pixels,
  placeholderText,
  isLoading = false,
  accent = 'neutral',
  badge,
}: ImagePreviewCardProps) {
  const canvasRef = useRef<HTMLCanvasElement | null>(null);

  useEffect(() => {
    if (canvasRef.current && pixels) {
      renderPixelsToCanvas(canvasRef.current, pixels);
    }
  }, [pixels]);

  const borderClass =
    accent === 'indigo'
      ? 'border-indigo-200 bg-indigo-50/30'
      : accent === 'amber'
        ? 'border-amber-200 bg-amber-50/20'
        : 'border-slate-200 bg-slate-50/40';

  const badgeClass =
    accent === 'indigo'
      ? 'bg-indigo-100 text-indigo-800'
      : accent === 'amber'
        ? 'bg-amber-100 text-amber-800'
        : 'bg-slate-200 text-slate-700';

  return (
    <figure className={`flex flex-col rounded-xl border p-3.5 ${borderClass}`}>
      <div className="mb-2.5 flex items-center justify-between gap-2">
        <figcaption className="text-sm font-semibold text-slate-900">{title}</figcaption>
        {badge && (
          <span className={`rounded-full px-2 py-0.5 text-[10px] font-semibold ${badgeClass}`}>
            {badge}
          </span>
        )}
      </div>

      <div className="relative mx-auto flex aspect-square w-full max-w-[200px] items-center justify-center overflow-hidden rounded-lg border border-slate-800 bg-black shadow-inner">
        {pixels ? (
          <canvas
            ref={canvasRef}
            width={28}
            height={28}
            aria-label={`${title} 28 by 28 grayscale image`}
            className="pixelated h-full w-full"
          />
        ) : (
          <span className="px-3 text-center text-[11px] leading-snug text-slate-400">
            {placeholderText}
          </span>
        )}

        {isLoading && (
          <div className="absolute inset-0 flex flex-col items-center justify-center gap-1.5 bg-slate-950/75 text-white backdrop-blur-[1px]">
            <Loader2 className="h-5 w-5 animate-spin text-indigo-300" aria-hidden="true" />
            <span className="text-[11px] font-medium">Denoising…</span>
          </div>
        )}
      </div>

      <div className="mt-2.5 text-center">
        <p className="text-[11px] font-medium text-slate-600">{subtitle}</p>
        <p className="mt-0.5 text-[10px] text-slate-400">28 × 28 · Grayscale</p>
      </div>
    </figure>
  );
}

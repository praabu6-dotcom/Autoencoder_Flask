import { useEffect, useRef } from 'react';
import { Check } from 'lucide-react';
import { SAMPLE_DIGITS } from '../types';
import { renderPixelsToCanvas } from '../lib/canvas';

interface SampleDigitPickerProps {
  selectedDigit: number | null;
  activePixels: Float32Array | null;
  onSelectDigit: (digit: number) => void;
  disabled?: boolean;
}

export function SampleDigitPicker({
  selectedDigit,
  activePixels,
  onSelectDigit,
  disabled = false,
}: SampleDigitPickerProps) {
  const previewCanvasRef = useRef<HTMLCanvasElement | null>(null);

  useEffect(() => {
    if (previewCanvasRef.current && activePixels) {
      renderPixelsToCanvas(previewCanvasRef.current, activePixels);
    }
  }, [activePixels]);

  return (
    <div className="space-y-4">
      <p className="text-xs text-slate-600">
        Select one of the ten built-in MNIST-style 28×28 grayscale digits (white stroke on black
        background).
      </p>

      <div
        className="grid grid-cols-5 gap-2.5"
        role="radiogroup"
        aria-label="Sample handwritten digits"
      >
        {SAMPLE_DIGITS.map((sample) => {
          const isSelected = selectedDigit === sample.digit;
          return (
            <button
              key={sample.digit}
              type="button"
              role="radio"
              aria-checked={isSelected}
              aria-label={`Select ${sample.label}`}
              disabled={disabled}
              onClick={() => onSelectDigit(sample.digit)}
              className={`group relative flex flex-col items-center rounded-xl border p-2 transition ${
                isSelected
                  ? 'border-indigo-600 bg-indigo-50/70 ring-2 ring-indigo-500/25'
                  : 'border-slate-200 bg-white hover:border-indigo-300 hover:bg-slate-50'
              } disabled:cursor-not-allowed disabled:opacity-50`}
            >
              {isSelected && (
                <span
                  aria-hidden="true"
                  className="absolute right-1.5 top-1.5 flex h-4 w-4 items-center justify-center rounded-full bg-indigo-600 text-white"
                >
                  <Check className="h-2.5 w-2.5" />
                </span>
              )}
              <div className="overflow-hidden rounded-md border border-slate-800 bg-black p-0.5">
                <img
                  src={sample.src}
                  alt={`Sample handwritten digit ${sample.digit}`}
                  className="pixelated h-11 w-11 object-contain"
                  draggable={false}
                />
              </div>
              <span
                className={`mt-1.5 text-xs font-semibold ${
                  isSelected ? 'text-indigo-700' : 'text-slate-700'
                }`}
              >
                {sample.digit}
              </span>
            </button>
          );
        })}
      </div>

      {selectedDigit !== null && activePixels && (
        <div className="flex items-center gap-3 rounded-xl border border-slate-200 bg-slate-50 p-3">
          <canvas
            ref={previewCanvasRef}
            width={28}
            height={28}
            aria-label={`28 by 28 model input preview for digit ${selectedDigit}`}
            className="pixelated h-14 w-14 shrink-0 rounded-lg border border-slate-800 bg-black"
          />
          <div>
            <p className="text-xs font-semibold text-slate-900">
              Selected: Digit {selectedDigit}
            </p>
            <p className="mt-0.5 text-[11px] text-slate-600">
              28 × 28 grayscale tensor ready · Normalized to <code className="font-mono">[0, 1]</code>
            </p>
          </div>
        </div>
      )}
    </div>
  );
}

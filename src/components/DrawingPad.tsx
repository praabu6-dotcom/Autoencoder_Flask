import { useCallback, useEffect, useRef, useState, type PointerEvent } from 'react';
import { Eraser, Undo2, Sparkles } from 'lucide-react';
import { drawingCanvasToPixels, renderPixelsToCanvas } from '../lib/canvas';
import { hasVisibleSignal } from '../lib/imagePreprocessing';
import { PIXEL_COUNT } from '../types';

const CANVAS_RESOLUTION = 280;

interface DrawingPadProps {
  onCommitDrawing: (pixels: Float32Array) => void;
  onDraftChange?: (pixels: Float32Array) => void;
  disabled?: boolean;
}

export function DrawingPad({ onCommitDrawing, onDraftChange, disabled = false }: DrawingPadProps) {
  const canvasRef = useRef<HTMLCanvasElement | null>(null);
  const previewRef = useRef<HTMLCanvasElement | null>(null);
  const isDrawingRef = useRef(false);
  const lastPointRef = useRef<{ x: number; y: number } | null>(null);
  const historyRef = useRef<ImageData[]>([]);

  const [brushSize, setBrushSize] = useState(22);
  const [centerDigit, setCenterDigit] = useState(true);
  const [canUndo, setCanUndo] = useState(false);
  const [hasStrokes, setHasStrokes] = useState(false);

  const fillBlack = useCallback(() => {
    const canvas = canvasRef.current;
    if (!canvas) return;
    const ctx = canvas.getContext('2d', { willReadFrequently: true });
    if (!ctx) return;
    ctx.fillStyle = '#000000';
    ctx.fillRect(0, 0, canvas.width, canvas.height);
  }, []);

  const syncPreview = useCallback(
    (notifyParent = true) => {
      const canvas = canvasRef.current;
      if (!canvas) return;
      const pixels = drawingCanvasToPixels(canvas, centerDigit);
      if (previewRef.current) {
        renderPixelsToCanvas(previewRef.current, pixels);
      }
      const visible = hasVisibleSignal(pixels);
      setHasStrokes(visible);
      if (notifyParent && onDraftChange) {
        onDraftChange(pixels);
      }
      return pixels;
    },
    [centerDigit, onDraftChange],
  );

  useEffect(() => {
    fillBlack();
    if (previewRef.current) {
      renderPixelsToCanvas(previewRef.current, new Float32Array(PIXEL_COUNT));
    }
  }, [fillBlack]);

  // Re-sync 28x28 preview when centering toggle changes
  useEffect(() => {
    syncPreview(true);
  }, [centerDigit, syncPreview]);

  const getCanvasPoint = (e: PointerEvent<HTMLCanvasElement>) => {
    const canvas = canvasRef.current;
    if (!canvas) return { x: 0, y: 0 };
    const rect = canvas.getBoundingClientRect();
    return {
      x: ((e.clientX - rect.left) / rect.width) * canvas.width,
      y: ((e.clientY - rect.top) / rect.height) * canvas.height,
    };
  };

  const handlePointerDown = (e: PointerEvent<HTMLCanvasElement>) => {
    if (disabled) return;
    const canvas = canvasRef.current;
    if (!canvas) return;
    const ctx = canvas.getContext('2d', { willReadFrequently: true });
    if (!ctx) return;

    e.preventDefault();
    canvas.setPointerCapture(e.pointerId);

    // Save snapshot for Undo (cap at 25 strokes)
    historyRef.current.push(ctx.getImageData(0, 0, canvas.width, canvas.height));
    if (historyRef.current.length > 25) {
      historyRef.current.shift();
    }
    setCanUndo(true);

    const pt = getCanvasPoint(e);
    isDrawingRef.current = true;
    lastPointRef.current = pt;

    // Draw an initial dot so single taps register cleanly
    ctx.fillStyle = '#ffffff';
    ctx.beginPath();
    ctx.arc(pt.x, pt.y, brushSize / 2, 0, Math.PI * 2);
    ctx.fill();
    syncPreview(true);
  };

  const handlePointerMove = (e: PointerEvent<HTMLCanvasElement>) => {
    if (!isDrawingRef.current || disabled) return;
    const canvas = canvasRef.current;
    if (!canvas) return;
    const ctx = canvas.getContext('2d', { willReadFrequently: true });
    if (!ctx || !lastPointRef.current) return;

    e.preventDefault();
    const pt = getCanvasPoint(e);
    ctx.strokeStyle = '#ffffff';
    ctx.lineWidth = brushSize;
    ctx.lineCap = 'round';
    ctx.lineJoin = 'round';
    ctx.beginPath();
    ctx.moveTo(lastPointRef.current.x, lastPointRef.current.y);
    ctx.lineTo(pt.x, pt.y);
    ctx.stroke();

    lastPointRef.current = pt;
    syncPreview(true);
  };

  const finishStroke = (e: PointerEvent<HTMLCanvasElement>) => {
    if (!isDrawingRef.current) return;
    isDrawingRef.current = false;
    lastPointRef.current = null;
    try {
      e.currentTarget.releasePointerCapture(e.pointerId);
    } catch {
      // Ignore if pointer capture already released
    }
    syncPreview(true);
  };

  const handleUndo = () => {
    const canvas = canvasRef.current;
    if (!canvas || historyRef.current.length === 0) return;
    const ctx = canvas.getContext('2d', { willReadFrequently: true });
    if (!ctx) return;

    const previous = historyRef.current.pop();
    if (previous) {
      ctx.putImageData(previous, 0, 0);
    }
    setCanUndo(historyRef.current.length > 0);
    syncPreview(true);
  };

  const handleClear = () => {
    historyRef.current = [];
    setCanUndo(false);
    fillBlack();
    syncPreview(true);
  };

  const handleUseDrawing = () => {
    const pixels = syncPreview(false);
    if (pixels) {
      onCommitDrawing(pixels);
    }
  };

  return (
    <div className="space-y-4">
      <p className="text-xs text-slate-600">
        Draw a single digit (0–9) with mouse, trackpad, or touch. White strokes on black match the
        MNIST training convention.
      </p>

      <div className="flex flex-col items-center gap-4 sm:flex-row sm:items-start">
        <div className="w-full max-w-[260px] shrink-0">
          <canvas
            ref={canvasRef}
            width={CANVAS_RESOLUTION}
            height={CANVAS_RESOLUTION}
            onPointerDown={handlePointerDown}
            onPointerMove={handlePointerMove}
            onPointerUp={finishStroke}
            onPointerCancel={finishStroke}
            aria-label="Digit drawing canvas. Draw a handwritten digit using pointer or touch."
            className="aspect-square w-full touch-none cursor-crosshair rounded-xl border-2 border-slate-300 bg-black shadow-inner transition hover:border-indigo-400"
          />
        </div>

        <div className="flex w-full flex-1 flex-col gap-3">
          <div>
            <div className="flex items-center justify-between text-xs font-medium text-slate-700">
              <label htmlFor="brush-size-slider">Brush size</label>
              <span className="font-mono text-slate-900">{brushSize}px</span>
            </div>
            <input
              id="brush-size-slider"
              type="range"
              min={10}
              max={38}
              step={2}
              value={brushSize}
              onChange={(e) => setBrushSize(Number(e.target.value))}
              disabled={disabled}
              className="studio-slider mt-2 w-full"
            />
          </div>

          <label className="flex cursor-pointer items-center gap-2 text-xs text-slate-700">
            <input
              type="checkbox"
              checked={centerDigit}
              onChange={(e) => setCenterDigit(e.target.checked)}
              disabled={disabled}
              className="h-4 w-4 rounded border-slate-300 text-indigo-600 focus:ring-indigo-500"
            />
            <span>Auto-center digit (MNIST-style margin)</span>
          </label>

          <div className="flex gap-2">
            <button
              type="button"
              onClick={handleUndo}
              disabled={!canUndo || disabled}
              className="inline-flex flex-1 items-center justify-center gap-1.5 rounded-lg border border-slate-200 bg-white px-3 py-2 text-xs font-medium text-slate-700 transition hover:bg-slate-50 disabled:cursor-not-allowed disabled:opacity-45"
            >
              <Undo2 className="h-3.5 w-3.5" aria-hidden="true" />
              Undo
            </button>
            <button
              type="button"
              onClick={handleClear}
              disabled={disabled}
              className="inline-flex flex-1 items-center justify-center gap-1.5 rounded-lg border border-slate-200 bg-white px-3 py-2 text-xs font-medium text-slate-700 transition hover:bg-slate-50 disabled:cursor-not-allowed disabled:opacity-45"
            >
              <Eraser className="h-3.5 w-3.5" aria-hidden="true" />
              Clear
            </button>
          </div>

          <div className="flex items-center gap-3 rounded-xl border border-slate-200 bg-slate-50 p-2.5">
            <canvas
              ref={previewRef}
              width={28}
              height={28}
              aria-label="28 by 28 model input preview of your drawing"
              className="pixelated h-14 w-14 shrink-0 rounded-lg border border-slate-800 bg-black"
            />
            <div className="min-w-0">
              <p className="text-xs font-semibold text-slate-900">Model input preview</p>
              <p className="mt-0.5 text-[11px] text-slate-600">
                28 × 28 · Grayscale {hasStrokes ? 'ready' : '(blank)'}
              </p>
            </div>
          </div>

          <button
            type="button"
            onClick={handleUseDrawing}
            disabled={!hasStrokes || disabled}
            className="inline-flex items-center justify-center gap-1.5 rounded-lg bg-slate-900 px-3 py-2 text-xs font-semibold text-white transition hover:bg-slate-800 disabled:cursor-not-allowed disabled:opacity-45"
          >
            <Sparkles className="h-3.5 w-3.5" aria-hidden="true" />
            Use &amp; denoise drawing
          </button>
        </div>
      </div>
    </div>
  );
}

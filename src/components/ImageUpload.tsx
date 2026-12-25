import { useCallback, useEffect, useRef, useState, type ChangeEvent, type DragEvent } from 'react';
import { Upload, AlertTriangle, Lock, Contrast, Focus } from 'lucide-react';
import {
  estimateIsLightBackground,
  loadHtmlImage,
  preprocessImageElement,
  rgbaToGrayscale,
  validateImageFile,
} from '../lib/imagePreprocessing';
import { renderPixelsToCanvas } from '../lib/canvas';
import type { UploadOptions } from '../types';

interface ImageUploadProps {
  onPixelsReady: (pixels: Float32Array, filename: string) => void;
  disabled?: boolean;
}

export function ImageUpload({ onPixelsReady, disabled = false }: ImageUploadProps) {
  const inputRef = useRef<HTMLInputElement | null>(null);
  const previewRef = useRef<HTMLCanvasElement | null>(null);
  const loadedImageRef = useRef<HTMLImageElement | null>(null);
  const objectUrlRef = useRef<string | null>(null);

  const [isDragging, setIsDragging] = useState(false);
  const [error, setError] = useState<string | null>(null);
  const [fileName, setFileName] = useState<string | null>(null);
  const [rawPreviewUrl, setRawPreviewUrl] = useState<string | null>(null);
  const [processedPixels, setProcessedPixels] = useState<Float32Array | null>(null);
  const [options, setOptions] = useState<UploadOptions>({
    invert: false,
    centerDigit: true,
  });

  useEffect(() => {
    return () => {
      if (objectUrlRef.current) {
        URL.revokeObjectURL(objectUrlRef.current);
      }
    };
  }, []);

  const reprocess = useCallback(
    (img: HTMLImageElement, nextOptions: UploadOptions, name: string) => {
      try {
        const pixels = preprocessImageElement(img, nextOptions);
        setProcessedPixels(pixels);
        setError(null);
        onPixelsReady(pixels, name);
      } catch (err) {
        setError(err instanceof Error ? err.message : 'Failed to preprocess image.');
      }
    },
    [onPixelsReady],
  );

  useEffect(() => {
    if (previewRef.current && processedPixels) {
      renderPixelsToCanvas(previewRef.current, processedPixels);
    }
  }, [processedPixels]);

  const handleFile = useCallback(
    async (file: File) => {
      const validation = validateImageFile(file);
      if (!validation.valid) {
        setError(validation.error ?? 'Invalid file.');
        return;
      }

      if (objectUrlRef.current) {
        URL.revokeObjectURL(objectUrlRef.current);
      }
      const nextUrl = URL.createObjectURL(file);
      objectUrlRef.current = nextUrl;

      try {
        const img = await loadHtmlImage(nextUrl);
        loadedImageRef.current = img;
        setFileName(file.name);
        setRawPreviewUrl(nextUrl);

        // Suggest initial invert setting based on border brightness; user can always toggle it.
        const probe = document.createElement('canvas');
        probe.width = 32;
        probe.height = 32;
        const pCtx = probe.getContext('2d', { willReadFrequently: true });
        let suggestedInvert = options.invert;
        if (pCtx) {
          pCtx.fillStyle = '#000000';
          pCtx.fillRect(0, 0, 32, 32);
          pCtx.drawImage(img, 0, 0, 32, 32);
          const gray = rgbaToGrayscale(pCtx.getImageData(0, 0, 32, 32).data, 32, 32);
          suggestedInvert = estimateIsLightBackground(gray, 32, 32);
        }

        const nextOptions: UploadOptions = { ...options, invert: suggestedInvert };
        setOptions(nextOptions);
        reprocess(img, nextOptions, file.name);
      } catch (err) {
        setError(err instanceof Error ? err.message : 'Could not decode image.');
      }
    },
    [options, reprocess],
  );

  const handleInputChange = (e: ChangeEvent<HTMLInputElement>) => {
    const file = e.target.files?.[0];
    if (file) {
      void handleFile(file);
    }
    e.target.value = '';
  };

  const handleDrop = (e: DragEvent<HTMLDivElement>) => {
    e.preventDefault();
    setIsDragging(false);
    if (disabled) return;
    const file = e.dataTransfer.files?.[0];
    if (file) {
      void handleFile(file);
    }
  };

  const toggleOption = (key: keyof UploadOptions) => {
    const next: UploadOptions = { ...options, [key]: !options[key] };
    setOptions(next);
    if (loadedImageRef.current && fileName) {
      reprocess(loadedImageRef.current, next, fileName);
    }
  };

  return (
    <div className="space-y-4">
      <div
        onDragOver={(e) => {
          e.preventDefault();
          if (!disabled) setIsDragging(true);
        }}
        onDragLeave={() => setIsDragging(false)}
        onDrop={handleDrop}
        className={`relative rounded-xl border-2 border-dashed p-5 text-center transition ${
          isDragging
            ? 'border-indigo-500 bg-indigo-50/70'
            : 'border-slate-300 bg-slate-50/60 hover:border-indigo-400'
        }`}
      >
        <input
          ref={inputRef}
          type="file"
          accept=".png,.jpg,.jpeg,image/png,image/jpeg"
          onChange={handleInputChange}
          disabled={disabled}
          aria-label="Upload a PNG or JPEG image"
          className="sr-only"
        />
        <Upload className="mx-auto h-7 w-7 text-slate-400" aria-hidden="true" />
        <p className="mt-2 text-xs font-medium text-slate-800">
          Drag and drop an image here, or{' '}
          <button
            type="button"
            disabled={disabled}
            onClick={() => inputRef.current?.click()}
            className="font-semibold text-indigo-600 underline decoration-indigo-300 underline-offset-2 hover:text-indigo-700 disabled:opacity-50"
          >
            browse files
          </button>
        </p>
        <p className="mt-1 text-[11px] text-slate-500">PNG, JPG, or JPEG · Maximum 10 MB</p>
      </div>

      {error && (
        <div
          role="alert"
          className="flex items-start gap-2 rounded-lg border border-rose-200 bg-rose-50 px-3 py-2 text-xs text-rose-800"
        >
          <AlertTriangle className="mt-0.5 h-3.5 w-3.5 shrink-0" aria-hidden="true" />
          <span>{error}</span>
        </div>
      )}

      <div className="grid gap-2 sm:grid-cols-2">
        <button
          type="button"
          onClick={() => toggleOption('invert')}
          aria-pressed={options.invert}
          className={`flex items-center gap-2 rounded-lg border px-3 py-2 text-left text-xs font-medium transition ${
            options.invert
              ? 'border-indigo-500 bg-indigo-50 text-indigo-800'
              : 'border-slate-200 bg-white text-slate-700 hover:bg-slate-50'
          }`}
        >
          <Contrast className="h-3.5 w-3.5 shrink-0" aria-hidden="true" />
          <span>Invert colors ({options.invert ? 'On' : 'Off'})</span>
        </button>

        <button
          type="button"
          onClick={() => toggleOption('centerDigit')}
          aria-pressed={options.centerDigit}
          className={`flex items-center gap-2 rounded-lg border px-3 py-2 text-left text-xs font-medium transition ${
            options.centerDigit
              ? 'border-indigo-500 bg-indigo-50 text-indigo-800'
              : 'border-slate-200 bg-white text-slate-700 hover:bg-slate-50'
          }`}
        >
          <Focus className="h-3.5 w-3.5 shrink-0" aria-hidden="true" />
          <span>Auto-center ({options.centerDigit ? 'On' : 'Off'})</span>
        </button>
      </div>

      {rawPreviewUrl && processedPixels && (
        <div className="flex flex-wrap items-center gap-4 rounded-xl border border-slate-200 bg-slate-50 p-3">
          <div className="text-center">
            <img
              src={rawPreviewUrl}
              alt="Uploaded source preview"
              className="h-14 w-14 rounded-lg border border-slate-300 bg-white object-contain"
            />
            <span className="mt-1 block text-[10px] text-slate-500">Uploaded</span>
          </div>
          <span className="text-slate-400" aria-hidden="true">
            →
          </span>
          <div className="text-center">
            <canvas
              ref={previewRef}
              width={28}
              height={28}
              aria-label="Preprocessed 28 by 28 model input preview"
              className="pixelated h-14 w-14 rounded-lg border border-slate-800 bg-black"
            />
            <span className="mt-1 block text-[10px] text-slate-500">28×28 Input</span>
          </div>
          <div className="min-w-0 flex-1">
            <p className="truncate text-xs font-semibold text-slate-900">{fileName}</p>
            <p className="mt-0.5 text-[11px] text-slate-600">
              Grayscale · aspect-fit · normalized to <code className="font-mono">[0, 1]</code>
            </p>
            <p className="mt-0.5 text-[10px] text-slate-500">
              Toggle <strong>Invert colors</strong> if your digit looks black on a white square.
            </p>
          </div>
        </div>
      )}

      <div className="flex items-start gap-2 rounded-lg border border-slate-200 bg-white px-3 py-2 text-[11px] text-slate-600">
        <Lock className="mt-0.5 h-3.5 w-3.5 shrink-0 text-slate-400" aria-hidden="true" />
        <p>
          <strong>Processed locally.</strong> This model is trained on small handwritten digit-like
          images (white strokes on black). Arbitrary photos are not the intended input.
        </p>
      </div>
    </div>
  );
}

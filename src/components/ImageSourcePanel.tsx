import { Grid3x3, PenTool, UploadCloud } from 'lucide-react';
import type { InputSource } from '../types';
import { SampleDigitPicker } from './SampleDigitPicker';
import { DrawingPad } from './DrawingPad';
import { ImageUpload } from './ImageUpload';

interface ImageSourcePanelProps {
  selectedSource: InputSource;
  onSourceChange: (source: InputSource) => void;
  selectedDigit: number | null;
  activeOriginalPixels: Float32Array | null;
  onSelectSampleDigit: (digit: number) => void;
  onDrawingDraftChange: (pixels: Float32Array) => void;
  onCommitDrawing: (pixels: Float32Array) => void;
  onUploadPixelsReady: (pixels: Float32Array, filename: string) => void;
  disabled?: boolean;
}

const TABS: { id: InputSource; label: string; icon: typeof Grid3x3 }[] = [
  { id: 'sample', label: 'Sample digits', icon: Grid3x3 },
  { id: 'drawing', label: 'Draw a digit', icon: PenTool },
  { id: 'upload', label: 'Upload image', icon: UploadCloud },
];

export function ImageSourcePanel({
  selectedSource,
  onSourceChange,
  selectedDigit,
  activeOriginalPixels,
  onSelectSampleDigit,
  onDrawingDraftChange,
  onCommitDrawing,
  onUploadPixelsReady,
  disabled = false,
}: ImageSourcePanelProps) {
  return (
    <section
      aria-labelledby="input-panel-heading"
      className="rounded-2xl border border-slate-200 bg-white p-5 shadow-card"
    >
      <h2 id="input-panel-heading" className="text-base font-semibold text-slate-900">
        Choose an input
      </h2>

      <div
        role="tablist"
        aria-label="Input source options"
        className="mt-4 grid grid-cols-3 gap-1 rounded-xl bg-slate-100 p-1"
      >
        {TABS.map(({ id, label, icon: Icon }) => {
          const active = selectedSource === id;
          return (
            <button
              key={id}
              id={`tab-${id}`}
              type="button"
              role="tab"
              aria-selected={active}
              aria-controls={`panel-${id}`}
              onClick={() => onSourceChange(id)}
              className={`inline-flex items-center justify-center gap-1.5 rounded-lg px-2.5 py-2 text-xs font-medium transition ${
                active
                  ? 'bg-white text-indigo-700 shadow-sm'
                  : 'text-slate-600 hover:text-slate-900'
              }`}
            >
              <Icon className="h-3.5 w-3.5 shrink-0" aria-hidden="true" />
              <span className="truncate">{label}</span>
            </button>
          );
        })}
      </div>

      <div className="mt-5">
        <div
          id="panel-sample"
          role="tabpanel"
          aria-labelledby="tab-sample"
          hidden={selectedSource !== 'sample'}
        >
          <SampleDigitPicker
            selectedDigit={selectedDigit}
            activePixels={selectedSource === 'sample' ? activeOriginalPixels : null}
            onSelectDigit={onSelectSampleDigit}
            disabled={disabled}
          />
        </div>

        <div
          id="panel-drawing"
          role="tabpanel"
          aria-labelledby="tab-drawing"
          hidden={selectedSource !== 'drawing'}
        >
          <DrawingPad
            onDraftChange={onDrawingDraftChange}
            onCommitDrawing={onCommitDrawing}
            disabled={disabled}
          />
        </div>

        <div
          id="panel-upload"
          role="tabpanel"
          aria-labelledby="tab-upload"
          hidden={selectedSource !== 'upload'}
        >
          <ImageUpload onPixelsReady={onUploadPixelsReady} disabled={disabled} />
        </div>
      </div>
    </section>
  );
}

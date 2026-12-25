import { Download, AlertCircle, CheckCircle2, Loader2, Info } from 'lucide-react';
import type { InferenceStatus, ModelStatus } from '../types';

interface ProcessingStatusProps {
  modelStatus: ModelStatus;
  modelError: string | null;
  inferenceStatus: InferenceStatus;
  inferenceError: string | null;
  inferenceMs?: number;
  canDownload?: boolean;
  onDownload?: () => void;
}

export function ProcessingStatus({
  modelStatus,
  modelError,
  inferenceStatus,
  inferenceError,
  inferenceMs,
  canDownload = false,
  onDownload,
}: ProcessingStatusProps) {
  if (modelStatus === 'error' && modelError) {
    return (
      <div
        role="alert"
        aria-live="assertive"
        className="flex items-start gap-2.5 rounded-xl border border-rose-200 bg-rose-50 p-3 text-xs text-rose-900"
      >
        <AlertCircle className="mt-0.5 h-4 w-4 shrink-0 text-rose-600" aria-hidden="true" />
        <div>
          <p className="font-semibold">Model failed to load</p>
          <p className="mt-0.5 leading-relaxed text-rose-800">{modelError}</p>
        </div>
      </div>
    );
  }

  if (inferenceStatus === 'error' && inferenceError) {
    return (
      <div
        role="alert"
        aria-live="assertive"
        className="flex items-start gap-2.5 rounded-xl border border-rose-200 bg-rose-50 p-3 text-xs text-rose-900"
      >
        <AlertCircle className="mt-0.5 h-4 w-4 shrink-0 text-rose-600" aria-hidden="true" />
        <div>
          <p className="font-semibold">Inference error</p>
          <p className="mt-0.5 leading-relaxed text-rose-800">{inferenceError}</p>
        </div>
      </div>
    );
  }

  if (inferenceStatus === 'processing') {
    return (
      <div
        role="status"
        aria-live="polite"
        className="flex items-center gap-2.5 rounded-xl border border-indigo-200 bg-indigo-50 px-3.5 py-2.5 text-xs font-medium text-indigo-800"
      >
        <Loader2 className="h-4 w-4 animate-spin text-indigo-600" aria-hidden="true" />
        <span>Running TensorFlow.js autoencoder inference in browser…</span>
      </div>
    );
  }

  if (inferenceStatus === 'success') {
    return (
      <div
        role="status"
        aria-live="polite"
        className="flex flex-wrap items-center justify-between gap-2 rounded-xl border border-emerald-200 bg-emerald-50 px-3.5 py-2.5 text-xs text-emerald-900"
      >
        <div className="flex items-center gap-2 font-medium">
          <CheckCircle2 className="h-4 w-4 shrink-0 text-emerald-600" aria-hidden="true" />
          <span>
            Reconstruction complete
            {inferenceMs !== undefined ? ` in ${inferenceMs.toFixed(1)} ms` : ''}.
          </span>
        </div>
        {canDownload && onDownload && (
          <button
            type="button"
            onClick={onDownload}
            className="inline-flex items-center gap-1.5 rounded-lg border border-emerald-300 bg-white px-2.5 py-1 text-xs font-semibold text-emerald-800 transition hover:bg-emerald-100"
          >
            <Download className="h-3.5 w-3.5" aria-hidden="true" />
            Download PNG
          </button>
        )}
      </div>
    );
  }

  return (
    <div
      role="status"
      aria-live="polite"
      className="flex items-center gap-2 rounded-xl border border-slate-200 bg-slate-50 px-3.5 py-2.5 text-xs text-slate-600"
    >
      <Info className="h-4 w-4 shrink-0 text-slate-400" aria-hidden="true" />
      <span>
        {modelStatus === 'loading'
          ? 'Loading model in the background. You can pick a digit while it initializes.'
          : 'Choose an input, adjust noise strength, and click Run denoising.'}
      </span>
    </div>
  );
}

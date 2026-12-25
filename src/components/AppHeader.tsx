import { useState } from 'react';
import { HelpCircle, Loader2, CheckCircle2, AlertCircle, X, Layers, Cpu, ShieldCheck } from 'lucide-react';
import type { ModelStatus } from '../types';

interface AppHeaderProps {
  modelStatus: ModelStatus;
  backend: string;
  onRetryLoad: () => void;
}

export function AppHeader({ modelStatus, backend, onRetryLoad }: AppHeaderProps) {
  const [showHelp, setShowHelp] = useState(false);

  return (
    <header className="border-b border-slate-200 bg-white">
      <div className="mx-auto max-w-7xl px-4 py-5 sm:px-6 lg:px-8">
        <div className="flex flex-col gap-4 sm:flex-row sm:items-center sm:justify-between">
          <div className="flex items-start gap-3">
            <div className="flex h-10 w-10 shrink-0 items-center justify-center rounded-xl bg-indigo-600 text-white shadow-sm">
              <Layers className="h-5 w-5" aria-hidden="true" />
            </div>
            <div>
              <h1 className="text-xl font-bold tracking-tight text-slate-900 sm:text-2xl">
                Denoising Autoencoder Studio
              </h1>
              <p className="mt-0.5 text-sm text-slate-600">
                Add noise. Run the model. See the reconstruction.
              </p>
            </div>
          </div>

          <div className="flex flex-wrap items-center gap-2.5">
            <div
              role="status"
              aria-live="polite"
              className={`inline-flex items-center gap-2 rounded-full border px-3 py-1.5 text-xs font-medium ${
                modelStatus === 'ready'
                  ? 'border-emerald-200 bg-emerald-50 text-emerald-800'
                  : modelStatus === 'loading'
                    ? 'border-indigo-200 bg-indigo-50 text-indigo-800'
                    : 'border-rose-200 bg-rose-50 text-rose-800'
              }`}
            >
              {modelStatus === 'loading' && (
                <>
                  <Loader2 className="h-3.5 w-3.5 animate-spin" aria-hidden="true" />
                  <span>Model loading…</span>
                </>
              )}
              {modelStatus === 'ready' && (
                <>
                  <CheckCircle2 className="h-3.5 w-3.5" aria-hidden="true" />
                  <span>Model ready</span>
                  <span className="rounded bg-emerald-100 px-1.5 py-0.5 font-mono text-[10px] uppercase text-emerald-900">
                    {backend}
                  </span>
                </>
              )}
              {modelStatus === 'error' && (
                <>
                  <AlertCircle className="h-3.5 w-3.5" aria-hidden="true" />
                  <span>Model unavailable</span>
                  <button
                    type="button"
                    onClick={onRetryLoad}
                    className="ml-1 underline decoration-rose-400 underline-offset-2 hover:text-rose-950"
                  >
                    Retry
                  </button>
                </>
              )}
            </div>

            <button
              type="button"
              onClick={() => setShowHelp((prev) => !prev)}
              aria-expanded={showHelp}
              aria-controls="how-it-works-panel"
              className="inline-flex items-center gap-1.5 rounded-lg border border-slate-200 bg-white px-3 py-1.5 text-xs font-medium text-slate-700 transition hover:bg-slate-50"
            >
              {showHelp ? (
                <X className="h-3.5 w-3.5" aria-hidden="true" />
              ) : (
                <HelpCircle className="h-3.5 w-3.5" aria-hidden="true" />
              )}
              How it works
            </button>
          </div>
        </div>

        {showHelp && (
          <section
            id="how-it-works-panel"
            aria-label="How the denoising autoencoder works"
            className="mt-4 rounded-xl border border-indigo-100 bg-indigo-50/50 p-4 text-sm text-slate-700"
          >
            <div className="grid gap-4 md:grid-cols-3">
              <div className="flex gap-2.5">
                <Layers className="mt-0.5 h-4 w-4 shrink-0 text-indigo-600" aria-hidden="true" />
                <div>
                  <h2 className="font-semibold text-slate-900">1. Canonical 28×28 input</h2>
                  <p className="mt-1 text-xs leading-relaxed text-slate-600">
                    Samples, drawings, and uploads are converted to grayscale, normalized to{' '}
                    <code className="font-mono text-slate-800">[0, 1]</code>, and shaped as{' '}
                    <code className="font-mono text-slate-800">[1, 28, 28, 1]</code> using white
                    strokes on a black background.
                  </p>
                </div>
              </div>
              <div className="flex gap-2.5">
                <Cpu className="mt-0.5 h-4 w-4 shrink-0 text-indigo-600" aria-hidden="true" />
                <div>
                  <h2 className="font-semibold text-slate-900">2. Convolutional autoencoder</h2>
                  <p className="mt-1 text-xs leading-relaxed text-slate-600">
                    Gaussian noise is added using Box–Muller sampling and clamped to{' '}
                    <code className="font-mono text-slate-800">[0, 1]</code>. The exact noisy
                    tensor passes through the supplied 5-Conv2D encoder-decoder with sigmoid output.
                  </p>
                </div>
              </div>
              <div className="flex gap-2.5">
                <ShieldCheck className="mt-0.5 h-4 w-4 shrink-0 text-indigo-600" aria-hidden="true" />
                <div>
                  <h2 className="font-semibold text-slate-900">3. 100% browser-side</h2>
                  <p className="mt-1 text-xs leading-relaxed text-slate-600">
                    TensorFlow.js runs inference locally on your device (WebGL with CPU fallback).
                    No images or drawings are ever uploaded to a server.
                  </p>
                </div>
              </div>
            </div>
          </section>
        )}
      </div>
    </header>
  );
}

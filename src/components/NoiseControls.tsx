import { RefreshCw, Play, RotateCcw, Loader2, Sliders } from 'lucide-react';
import { MAX_NOISE_SIGMA, MIN_NOISE_SIGMA } from '../types';

interface NoiseControlsProps {
  noiseSigma: number;
  lastRunSigma: number | null;
  hasInput: boolean;
  isProcessing: boolean;
  onSigmaChange: (sigma: number) => void;
  onRegenerateNoise: () => void;
  onRunDenoising: () => void;
  onReset: () => void;
}

export function NoiseControls({
  noiseSigma,
  lastRunSigma,
  hasInput,
  isProcessing,
  onSigmaChange,
  onRegenerateNoise,
  onRunDenoising,
  onReset,
}: NoiseControlsProps) {
  const sigmaChanged = lastRunSigma !== null && Math.abs(lastRunSigma - noiseSigma) > 0.001;

  return (
    <section
      aria-labelledby="noise-controls-heading"
      className="rounded-2xl border border-slate-200 bg-white p-5 shadow-card"
    >
      <div className="flex items-center justify-between gap-2">
        <div className="flex items-center gap-2">
          <Sliders className="h-4 w-4 text-indigo-600" aria-hidden="true" />
          <h2 id="noise-controls-heading" className="text-base font-semibold text-slate-900">
            Noise &amp; inference controls
          </h2>
        </div>
        <span className="rounded-full bg-slate-100 px-2.5 py-0.5 text-[11px] font-medium text-slate-600">
          Gaussian
        </span>
      </div>

      <div className="mt-4">
        <div className="flex items-center justify-between text-sm">
          <label htmlFor="noise-sigma-slider" className="font-medium text-slate-700">
            Noise strength (σ)
          </label>
          <span
            data-testid="noise-sigma-value"
            className="rounded-md border border-slate-200 bg-slate-50 px-2 py-0.5 font-mono text-xs font-semibold text-slate-900"
          >
            {noiseSigma.toFixed(2)}
          </span>
        </div>

        <input
          id="noise-sigma-slider"
          type="range"
          min={MIN_NOISE_SIGMA}
          max={MAX_NOISE_SIGMA}
          step={0.01}
          value={noiseSigma}
          onChange={(e) => onSigmaChange(Number(e.target.value))}
          disabled={isProcessing}
          className="studio-slider mt-2.5 w-full"
        />

        <div className="mt-1 flex justify-between text-[11px] text-slate-500">
          <span>0.00 (Clean)</span>
          <span>0.25 (Default)</span>
          <span>0.80 (Heavy)</span>
        </div>

        {sigmaChanged && (
          <p className="mt-2 text-[11px] font-medium text-indigo-700">
            Noise level updated to {noiseSigma.toFixed(2)}. Run denoising to apply it to a new
            inference pass.
          </p>
        )}
      </div>

      <div className="mt-5 flex flex-col gap-2.5 sm:flex-row">
        <button
          type="button"
          onClick={onRunDenoising}
          disabled={!hasInput || isProcessing}
          className="inline-flex flex-1 items-center justify-center gap-2 rounded-xl bg-indigo-600 px-4 py-2.5 text-sm font-semibold text-white shadow-sm transition hover:bg-indigo-700 disabled:cursor-not-allowed disabled:bg-indigo-300"
        >
          {isProcessing ? (
            <>
              <Loader2 className="h-4 w-4 animate-spin" aria-hidden="true" />
              <span>Running model…</span>
            </>
          ) : (
            <>
              <Play className="h-4 w-4" aria-hidden="true" />
              <span>Run denoising</span>
            </>
          )}
        </button>

        <button
          type="button"
          onClick={onRegenerateNoise}
          disabled={!hasInput || isProcessing}
          className="inline-flex items-center justify-center gap-1.5 rounded-xl border border-slate-200 bg-white px-3.5 py-2.5 text-sm font-medium text-slate-700 transition hover:bg-slate-50 disabled:cursor-not-allowed disabled:opacity-45"
        >
          <RefreshCw className="h-4 w-4" aria-hidden="true" />
          <span>Regenerate noise</span>
        </button>

        <button
          type="button"
          onClick={onReset}
          disabled={isProcessing}
          aria-label="Reset studio to default sample and noise level"
          className="inline-flex items-center justify-center gap-1.5 rounded-xl border border-slate-200 bg-white px-3.5 py-2.5 text-sm font-medium text-slate-600 transition hover:bg-slate-50 hover:text-slate-900 disabled:cursor-not-allowed disabled:opacity-45"
        >
          <RotateCcw className="h-4 w-4" aria-hidden="true" />
          <span className="sm:hidden lg:inline">Reset</span>
        </button>
      </div>
    </section>
  );
}

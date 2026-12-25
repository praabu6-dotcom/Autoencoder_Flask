import { Play, Sparkles } from 'lucide-react';
import type { InferenceStatus, ModelStatus, ReconstructionMetrics } from '../types';
import { downloadPixelsAsPng } from '../lib/canvas';
import { ImagePreviewCard } from './ImagePreviewCard';
import { ProcessingStatus } from './ProcessingStatus';

interface ImageComparisonProps {
  originalPixels: Float32Array | null;
  noisyPixels: Float32Array | null;
  reconstructedPixels: Float32Array | null;
  lastRunSigma: number | null;
  metrics: ReconstructionMetrics | null;
  modelStatus: ModelStatus;
  modelError: string | null;
  inferenceStatus: InferenceStatus;
  inferenceError: string | null;
  onRunAgain: () => void;
  sourceLabel: string;
}

export function ImageComparison({
  originalPixels,
  noisyPixels,
  reconstructedPixels,
  lastRunSigma,
  metrics,
  modelStatus,
  modelError,
  inferenceStatus,
  inferenceError,
  onRunAgain,
  sourceLabel,
}: ImageComparisonProps) {
  const isProcessing = inferenceStatus === 'processing';
  const hasReconstruction = reconstructedPixels !== null;

  const handleDownload = () => {
    if (!reconstructedPixels) return;
    const slug = sourceLabel.toLowerCase().replace(/[^a-z0-9]+/g, '-');
    downloadPixelsAsPng(reconstructedPixels, `denoised-${slug}.png`, 10);
  };

  const mseDelta =
    metrics && metrics.noisyMse > 0
      ? ((metrics.noisyMse - metrics.reconstructedMse) / metrics.noisyMse) * 100
      : null;

  return (
    <section
      aria-labelledby="results-panel-heading"
      className="flex flex-col gap-5 rounded-2xl border border-slate-200 bg-white p-5 shadow-card"
    >
      <div className="flex flex-wrap items-center justify-between gap-2">
        <div>
          <h2 id="results-panel-heading" className="text-base font-semibold text-slate-900">
            Reconstruction results
          </h2>
          <p className="mt-0.5 text-xs text-slate-500">
            Side-by-side comparison of the exact tensors entering and leaving the network.
          </p>
        </div>

        {hasReconstruction && (
          <button
            type="button"
            onClick={onRunAgain}
            disabled={isProcessing || !originalPixels}
            className="inline-flex items-center gap-1.5 rounded-lg border border-indigo-200 bg-indigo-50 px-3 py-1.5 text-xs font-semibold text-indigo-700 transition hover:bg-indigo-100 disabled:opacity-50"
          >
            <Play className="h-3.5 w-3.5" aria-hidden="true" />
            Run again
          </button>
        )}
      </div>

      <ProcessingStatus
        modelStatus={modelStatus}
        modelError={modelError}
        inferenceStatus={inferenceStatus}
        inferenceError={inferenceError}
        inferenceMs={metrics?.inferenceMs}
        canDownload={hasReconstruction}
        onDownload={handleDownload}
      />

      <div className="grid grid-cols-1 gap-4 sm:grid-cols-3">
        <ImagePreviewCard
          title="Original"
          subtitle="Processed clean input"
          pixels={originalPixels}
          placeholderText="Select, draw, or upload a digit"
          accent="neutral"
          badge="Source"
        />

        <ImagePreviewCard
          title="Noisy input"
          subtitle={
            lastRunSigma !== null
              ? `Gaussian noise (σ = ${lastRunSigma.toFixed(2)})`
              : 'Gaussian noise applied here'
          }
          pixels={noisyPixels}
          placeholderText="Generated when you run denoising"
          accent="amber"
          badge="Model input"
        />

        <ImagePreviewCard
          title="Reconstructed"
          subtitle="Reconstructed by model"
          pixels={reconstructedPixels}
          placeholderText="Autoencoder output appears here"
          isLoading={isProcessing}
          accent="indigo"
          badge="Output"
        />
      </div>

      {metrics && (
        <div className="rounded-xl border border-slate-200 bg-slate-50 p-4">
          <div className="flex items-center gap-1.5 text-xs font-semibold text-slate-800">
            <Sparkles className="h-3.5 w-3.5 text-indigo-600" aria-hidden="true" />
            <span>Reconstruction metrics vs. original</span>
          </div>
          <div className="mt-3 grid grid-cols-2 gap-3 sm:grid-cols-4">
            <div className="rounded-lg border border-slate-200 bg-white px-3 py-2">
              <p className="text-[10px] font-medium uppercase tracking-wide text-slate-500">
                Noisy MSE
              </p>
              <p className="mt-0.5 font-mono text-sm font-semibold text-slate-900">
                {metrics.noisyMse.toFixed(4)}
              </p>
            </div>
            <div className="rounded-lg border border-slate-200 bg-white px-3 py-2">
              <p className="text-[10px] font-medium uppercase tracking-wide text-slate-500">
                Output MSE
              </p>
              <p className="mt-0.5 font-mono text-sm font-semibold text-indigo-700">
                {metrics.reconstructedMse.toFixed(4)}
              </p>
            </div>
            <div className="rounded-lg border border-slate-200 bg-white px-3 py-2">
              <p className="text-[10px] font-medium uppercase tracking-wide text-slate-500">
                PSNR (Noisy → Out)
              </p>
              <p className="mt-0.5 font-mono text-sm font-semibold text-slate-900">
                {metrics.noisyPsnr.toFixed(1)} → {metrics.reconstructedPsnr.toFixed(1)} dB
              </p>
            </div>
            <div className="rounded-lg border border-slate-200 bg-white px-3 py-2">
              <p className="text-[10px] font-medium uppercase tracking-wide text-slate-500">
                MSE Reduction
              </p>
              <p
                className={`mt-0.5 font-mono text-sm font-semibold ${
                  mseDelta !== null && mseDelta >= 0 ? 'text-emerald-700' : 'text-amber-700'
                }`}
              >
                {mseDelta !== null ? `${mseDelta >= 0 ? '+' : ''}${mseDelta.toFixed(1)}%` : '—'}
              </p>
            </div>
          </div>
        </div>
      )}

      <p className="text-[11px] leading-relaxed text-slate-500">
        Note: Reconstruction is an approximation learned by the supplied convolutional autoencoder
        during training. No post-processing filter is applied to the neural network output.
      </p>
    </section>
  );
}

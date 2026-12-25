import { useCallback, useEffect, useState } from 'react';
import { AppHeader } from './components/AppHeader';
import { ImageSourcePanel } from './components/ImageSourcePanel';
import { NoiseControls } from './components/NoiseControls';
import { ImageComparison } from './components/ImageComparison';
import { AppFooter } from './components/AppFooter';
import { useAutoencoder } from './hooks/useAutoencoder';
import { loadSampleDigitPixels } from './lib/canvas';
import { hasVisibleSignal } from './lib/imagePreprocessing';
import { DEFAULT_NOISE_SIGMA, SAMPLE_DIGITS, type InputSource } from './types';

export default function App() {
  const [selectedSource, setSelectedSource] = useState<InputSource>('sample');
  const [selectedDigit, setSelectedDigit] = useState<number | null>(3);
  const [samplePixels, setSamplePixels] = useState<Float32Array | null>(null);
  const [drawingPixels, setDrawingPixels] = useState<Float32Array | null>(null);
  const [uploadPixels, setUploadPixels] = useState<Float32Array | null>(null);
  const [uploadLabel, setUploadLabel] = useState<string>('upload');
  const [sampleLoadError, setSampleLoadError] = useState<string | null>(null);

  const {
    modelStatus,
    modelError,
    backend,
    inferenceStatus,
    inferenceError,
    noisyPixels,
    reconstructedPixels,
    metrics,
    noiseSigma,
    lastRunSigma,
    setNoiseSigma,
    runDenoise,
    regenerateNoise,
    clearResults,
    retryLoadModel,
  } = useAutoencoder();

  const loadSample = useCallback(async (digit: number) => {
    const sample = SAMPLE_DIGITS.find((d) => d.digit === digit);
    if (!sample) return;
    try {
      setSampleLoadError(null);
      const pixels = await loadSampleDigitPixels(sample.src);
      setSamplePixels(pixels);
    } catch (err) {
      setSamplePixels(null);
      setSampleLoadError(err instanceof Error ? err.message : 'Failed to load sample digit.');
    }
  }, []);

  // Load default sample digit on first mount
  useEffect(() => {
    void loadSample(3);
  }, [loadSample]);

  const activeOriginalPixels: Float32Array | null =
    selectedSource === 'sample'
      ? samplePixels
      : selectedSource === 'drawing'
        ? drawingPixels && hasVisibleSignal(drawingPixels)
          ? drawingPixels
          : null
        : uploadPixels;

  const sourceLabel =
    selectedSource === 'sample'
      ? `digit-${selectedDigit ?? 'none'}`
      : selectedSource === 'drawing'
        ? 'drawing'
        : uploadLabel;

  const handleSourceChange = (nextSource: InputSource) => {
    if (nextSource === selectedSource) return;
    setSelectedSource(nextSource);
    clearResults();
  };

  const handleSelectSampleDigit = (digit: number) => {
    setSelectedDigit(digit);
    clearResults();
    void loadSample(digit);
  };

  const handleDrawingDraftChange = useCallback((pixels: Float32Array) => {
    setDrawingPixels(pixels);
  }, []);

  const handleCommitDrawing = useCallback(
    (pixels: Float32Array) => {
      setDrawingPixels(pixels);
      if (hasVisibleSignal(pixels)) {
        void runDenoise(pixels);
      }
    },
    [runDenoise],
  );

  const handleUploadPixelsReady = useCallback(
    (pixels: Float32Array, filename: string) => {
      setUploadPixels(pixels);
      setUploadLabel(filename);
      clearResults();
    },
    [clearResults],
  );

  const handleRunDenoising = () => {
    if (!activeOriginalPixels) return;
    void runDenoise(activeOriginalPixels);
  };

  const handleRegenerateNoise = () => {
    if (!activeOriginalPixels) return;
    const nextNoisy = regenerateNoise(activeOriginalPixels);
    // Keep UI truthful: run inference on that exact regenerated noisy image when model is ready
    if (modelStatus === 'ready') {
      void runDenoise(activeOriginalPixels, nextNoisy);
    }
  };

  const handleReset = () => {
    setSelectedSource('sample');
    setSelectedDigit(3);
    setNoiseSigma(DEFAULT_NOISE_SIGMA);
    clearResults();
    void loadSample(3);
  };

  return (
    <div className="flex min-h-screen flex-col bg-slate-50 text-slate-900">
      <AppHeader modelStatus={modelStatus} backend={backend} onRetryLoad={retryLoadModel} />

      <main className="mx-auto w-full max-w-7xl flex-1 px-4 py-6 sm:px-6 lg:px-8 lg:py-8">
        {sampleLoadError && (
          <div
            role="alert"
            className="mb-5 rounded-xl border border-rose-200 bg-rose-50 px-4 py-3 text-xs text-rose-800"
          >
            {sampleLoadError}
          </div>
        )}

        <div className="grid grid-cols-1 items-start gap-6 lg:grid-cols-12">
          <div className="space-y-6 lg:col-span-5">
            <ImageSourcePanel
              selectedSource={selectedSource}
              onSourceChange={handleSourceChange}
              selectedDigit={selectedDigit}
              activeOriginalPixels={activeOriginalPixels}
              onSelectSampleDigit={handleSelectSampleDigit}
              onDrawingDraftChange={handleDrawingDraftChange}
              onCommitDrawing={handleCommitDrawing}
              onUploadPixelsReady={handleUploadPixelsReady}
              disabled={inferenceStatus === 'processing'}
            />

            <NoiseControls
              noiseSigma={noiseSigma}
              lastRunSigma={lastRunSigma}
              hasInput={activeOriginalPixels !== null}
              isProcessing={inferenceStatus === 'processing'}
              onSigmaChange={setNoiseSigma}
              onRegenerateNoise={handleRegenerateNoise}
              onRunDenoising={handleRunDenoising}
              onReset={handleReset}
            />
          </div>

          <div className="lg:col-span-7">
            <ImageComparison
              originalPixels={activeOriginalPixels}
              noisyPixels={noisyPixels}
              reconstructedPixels={reconstructedPixels}
              lastRunSigma={lastRunSigma}
              metrics={metrics}
              modelStatus={modelStatus}
              modelError={modelError}
              inferenceStatus={inferenceStatus}
              inferenceError={inferenceError}
              onRunAgain={handleRunDenoising}
              sourceLabel={sourceLabel}
            />
          </div>
        </div>
      </main>

      <AppFooter />
    </div>
  );
}

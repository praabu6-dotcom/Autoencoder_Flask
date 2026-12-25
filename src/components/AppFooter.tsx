export function AppFooter() {
  return (
    <footer className="mt-10 border-t border-slate-200 bg-white">
      <div className="mx-auto flex max-w-7xl flex-col items-center justify-between gap-2 px-4 py-5 text-xs text-slate-500 sm:flex-row sm:px-6 lg:px-8">
        <p>Denoising Autoencoder Studio · Static client-side ML app powered by TensorFlow.js</p>
        <p className="font-mono text-[11px] text-slate-400">
          Sequential CNN · [1, 28, 28, 1] float32 · 12,193 params
        </p>
      </div>
    </footer>
  );
}

# Build Specification: Denoising Autoencoder Web App (Netlify)

> **Purpose:** Give this entire file to Antigravity as the implementation prompt. Build a polished, responsive web application where a user can select a sample digit, draw a digit, or upload an image, add noise, and view the autoencoder's reconstructed/denoised output.

## 1. Role and expected result

Act as a senior full-stack engineer and ML application engineer. Build a production-quality **static web application** that can be deployed to **Netlify**.

The app must:
- Let users choose a built-in sample digit.
- Let users draw a digit on a canvas.
- Let users upload an image.
- Show the clean/input image, the noisy image, and the model's reconstructed (denoised) image side by side.
- Let users control noise strength and regenerate noise.
- Run inference in the browser using the supplied trained model converted to TensorFlow.js format. Do not require a Python server or paid inference API at runtime.
- Include clear loading, error, empty, and success states.

Do not merely create a static mock-up. The upload, drawing, noise generation, preprocessing, model inference, and result display must work.

## 2. Supplied model: inspect and respect it

The supplied file is:

`denoising_autoencoder(1).h5`

The inspected HDF5 model metadata reports:
- Keras version recorded in the file: `3.15.1`
- Backend: TensorFlow
- Model type: `Sequential`
- Input shape: **`(None, 28, 28, 1)`**
- Input data type: `float32`
- Output: one-channel image, 28 × 28
- Final activation: `sigmoid`
- Training loss: `binary_crossentropy`
- Optimizer recorded in training metadata: Adam

Layer sequence recorded in the model:

| Layer | Configuration |
|---|---|
| Input | 28 × 28 × 1 |
| Conv2D | 32 filters, 3 × 3, same padding, ReLU |
| MaxPooling2D | 2 × 2, same padding |
| Conv2D | 16 filters, 3 × 3, same padding, ReLU |
| MaxPooling2D | 2 × 2, same padding |
| Conv2D | 16 filters, 3 × 3, same padding, ReLU |
| UpSampling2D | 2 × 2 |
| Conv2D | 32 filters, 3 × 3, same padding, ReLU |
| UpSampling2D | 2 × 2 |
| Conv2D | 1 filter, 3 × 3, same padding, sigmoid |

**Important constraints**
1. The model expects a grayscale, normalized 28 × 28 image with a channel dimension: `[1, 28, 28, 1]` for one prediction.
2. Pixel values must be `float32` in the range `[0, 1]`.
3. Do not change the model architecture or retrain it.
4. Do not assume it accepts RGB, arbitrary image dimensions, or a 3-channel tensor.
5. The `.h5` file is a Keras model file; browsers cannot load it directly with TensorFlow.js. Convert it to TensorFlow.js Layers format before deployment.
6. Validate conversion by running at least one test input through the original Keras model and converted TensorFlow.js model and comparing their output images. Document the maximum/mean absolute difference. Small floating-point differences are acceptable; large differences must be investigated.

## 3. Technology stack

Use:
- React
- TypeScript
- Vite
- Tailwind CSS
- TensorFlow.js (`@tensorflow/tfjs`) for browser inference
- Lucide React for icons
- HTML Canvas for drawing and image preprocessing
- Vitest for essential utility tests

Use stable, mutually compatible package versions. Keep dependencies lean. Do not add a backend unless absolutely required; the intended deployment is a Netlify static site.

## 4. Required project structure

Create this structure:

```text
denoising-autoencoder-app/
├── public/
│   ├── models/
│   │   └── denoising-autoencoder/
│   │       ├── model.json
│   │       └── group1-shard*.bin
│   ├── samples/
│   │   ├── digit-0.png
│   │   ├── digit-1.png
│   │   ├── digit-2.png
│   │   ├── digit-3.png
│   │   ├── digit-4.png
│   │   ├── digit-5.png
│   │   ├── digit-6.png
│   │   ├── digit-7.png
│   │   ├── digit-8.png
│   │   └── digit-9.png
│   └── favicon.svg
├── scripts/
│   ├── convert_model.py
│   └── validate_model.py
├── src/
│   ├── components/
│   │   ├── AppHeader.tsx
│   │   ├── ImageSourcePanel.tsx
│   │   ├── SampleDigitPicker.tsx
│   │   ├── DrawingPad.tsx
│   │   ├── ImageUpload.tsx
│   │   ├── NoiseControls.tsx
│   │   ├── ImageComparison.tsx
│   │   ├── ImagePreviewCard.tsx
│   │   ├── ProcessingStatus.tsx
│   │   └── AppFooter.tsx
│   ├── hooks/
│   │   └── useAutoencoder.ts
│   ├── lib/
│   │   ├── imagePreprocessing.ts
│   │   ├── noise.ts
│   │   ├── canvas.ts
│   │   └── model.ts
│   ├── types/
│   │   └── index.ts
│   ├── App.tsx
│   ├── main.tsx
│   └── index.css
├── tests/
│   ├── noise.test.ts
│   └── imagePreprocessing.test.ts
├── .env.example
├── .gitignore
├── index.html
├── netlify.toml
├── package.json
├── postcss.config.js
├── tailwind.config.js
├── tsconfig.json
├── vite.config.ts
└── README.md
```

Do not commit the original `.h5` file to the public folder. Keep it locally under a non-public location such as `models/source/denoising_autoencoder(1).h5`, or ask the developer to place it there. Only the converted TensorFlow.js model files belong in `public/models/`.

If sample digit images are not supplied, create ten clearly labelled, visually distinct MNIST-style digit samples as 28 × 28 grayscale PNGs, using a black background and white digit strokes. Do not download copyrighted datasets or images. Make the samples available as selectable cards.

## 5. Model conversion and validation

Create `scripts/convert_model.py` to convert the supplied H5 model to TensorFlow.js Layers format.

Expected output:

`public/models/denoising-autoencoder/model.json` and one or more weight shard `.bin` files.

Use TensorFlow.js converter tooling compatible with the Keras/TensorFlow version used. The H5 file records Keras 3.15.1, so check package compatibility rather than assuming an old converter will work. If the converter cannot load the Keras 3 H5 file directly:
- Use a compatible TensorFlow/Keras + tensorflowjs environment, or
- Load/export through a compatible Keras/TensorFlow SavedModel or supported intermediate format, then convert to TFJS Layers format.
- Do not silently rebuild a different network or discard weights.

The script should:
- Accept the H5 input path and output directory as command-line arguments.
- Print the loaded model summary and input/output shapes.
- Fail with a useful error message if the model cannot be loaded or converted.
- Preserve trained weights.

Create `scripts/validate_model.py` to:
- Load the original H5 model.
- Generate a deterministic test tensor of shape `(1, 28, 28, 1)` with values in `[0, 1]`.
- Run inference with the original model.
- Save the test input and expected output for comparison.
- Explain how to compare this output against the browser TensorFlow.js inference result.

Add conversion and validation instructions to README. Do not claim conversion succeeded unless the files are actually generated and checked.

## 6. User experience and visual design

Create a clean, modern ML demo dashboard. Visual direction:
- Light neutral background, white cards, subtle borders and shadows.
- Dark navy/charcoal typography.
- One restrained accent colour (indigo, blue, or violet).
- Generous spacing, rounded cards, clear hierarchy.
- Responsive desktop, tablet, and mobile layouts.
- Professional data/AI product feel; avoid a childish or overly decorative design.
- Use accessible contrast, keyboard focus states, labels, and descriptive button text.

Suggested page layout:

### Header
- Product title: **Denoising Autoencoder Studio**
- Subtitle: “Add noise. Run the model. See the reconstruction.”
- Small status indicator: `Model loading…`, `Model ready`, or `Model unavailable`.
- A compact “How it works” help dialog or expandable section.

### Main workspace
Use a two-column desktop layout:
- Left: **Choose an input**
- Right: **Reconstruction results**

On mobile, stack the panels vertically.

### Left panel: Choose an input
Provide three tabs:
1. **Sample digits**
2. **Draw a digit**
3. **Upload image**

**Sample digits**
- Show ten clickable digit cards (0–9).
- Clicking a sample selects it and displays its 28 × 28 source image.
- Include a visible selected state.
- Selecting a sample should automatically prepare the input and allow the user to run the process.

**Draw a digit**
- Provide a large, square drawing canvas with a dark background and white brush strokes, matching the common MNIST convention.
- Pointer and touch drawing must work.
- Controls: Clear, Undo (if implemented reliably), and Brush size.
- Add a “Use this drawing” or “Process drawing” action.
- Convert the drawing to the exact model input format using the preprocessing rules below.
- Provide a small 28 × 28 preview so the user can see what the model receives.

**Upload image**
- Accept PNG, JPG, and JPEG.
- Validate file type and size (maximum 10 MB).
- Show the uploaded image preview.
- Provide preprocessing options or sensible defaults:
  - Convert to grayscale.
  - Fit/crop/contain to a square.
  - Resize to 28 × 28.
  - Normalize to `[0, 1]`.
  - Allow an invert option because user images may have black digits on white backgrounds, while MNIST-style inputs generally use white digits on black backgrounds.
- Never upload the user's image to a server. Process it locally in the browser.
- Explain that arbitrary photos are not the intended input: this model is designed for small handwritten digit-like images.

### Noise controls
- Noise type: Gaussian noise.
- Noise amount slider: default around 0.25; range 0.00–0.80.
- Show the numeric value beside the slider.
- “Regenerate noise” button.
- “Run denoising” primary button.
- Optional “Reset” action.
- Use a seeded/random noise utility only if it improves reproducibility; otherwise normal random noise is fine.
- Clamp noisy pixels to `[0, 1]`.

### Right panel: Reconstruction results
Show three image cards in a row on desktop, stacked or horizontally scrollable on mobile:
1. **Original** – the processed clean input that is used as the source.
2. **Noisy input** – the input after Gaussian noise is added.
3. **Reconstructed** – the autoencoder's prediction.

Requirements:
- Display images enlarged with nearest-neighbour/pixelated rendering so 28 × 28 details remain visible.
- Show labels and a small “28 × 28 · Grayscale” caption.
- Keep the original, noisy, and reconstructed images aligned and the same display size.
- Do not call the model output “ground truth” or guarantee perfect denoising. Label it “Reconstructed by model”.
- Show an informative empty state before a run.
- Show a spinner/progress state during inference.
- Show an understandable error if model loading or inference fails.
- Add a “Run again” action after completion.

Optional but desirable:
- A before/after noise-strength comparison.
- A download button for the reconstructed image as PNG.
- A small note explaining that reconstruction is an approximation learned during training.

## 7. Image preprocessing rules

Implement preprocessing in reusable, tested functions.

### Canonical model input
Every source must become a `Float32Array` or Tensor with shape:

`[1, 28, 28, 1]`

Pixel values must be finite and in `[0, 1]`.

### MNIST-style convention
The sample and drawing images should use:
- Black background = `0`
- White digit strokes = `1`
- Grayscale values between 0 and 1 for anti-aliased edges

### Uploaded images
Implement a reliable preprocessing pipeline:
1. Decode image using browser APIs.
2. Draw it to an offscreen canvas.
3. Convert RGB to grayscale.
4. Fit the content into a square without distorting aspect ratio.
5. Center the content.
6. Resize to 28 × 28.
7. If the image has a white background and dark foreground, invert it or let the user toggle inversion.
8. Normalize pixel values to `[0, 1]`.
9. Return the 28 × 28 one-channel data.

For better digit recognition, optionally detect the non-background bounding box, add a small margin, and center the digit before resizing. Make this step robust and allow a simple contain/center fallback.

Important: The app should not silently invert an image incorrectly. Provide a visible invert toggle and a clear preview of the final 28 × 28 model input.

### Drawing canvas
- Canvas display may be high resolution for smooth drawing, but the exported model input must be exactly 28 × 28.
- Draw white strokes on a black background.
- Use rounded line caps and joins.
- Handle pointer events and touch.
- Ensure the exported pixels follow the same convention as the sample digits.

## 8. Noise generation

Implement Gaussian noise in `src/lib/noise.ts`.

For each pixel:

`noisyPixel = clamp(originalPixel + gaussianRandom(0, sigma), 0, 1)`

Use a Box–Muller Gaussian random generator or an equivalent tested implementation.

- `sigma` is controlled by the noise slider.
- Default sigma: `0.25`.
- Clamp the output to `[0, 1]`.
- Keep the original input unchanged.
- Regenerate noise should produce a new noisy image without changing the selected original.
- Use the noisy tensor as the model input.
- Display the actual noisy image used for inference, not a separately regenerated preview.

## 9. TensorFlow.js inference

Implement model loading and inference in `src/lib/model.ts` and `src/hooks/useAutoencoder.ts`.

Model URL:

`/models/denoising-autoencoder/model.json`

Requirements:
- Load the Layers model once and cache it.
- Display model-loading and model-ready states.
- Handle missing model files and incompatible model errors gracefully.
- Use `tf.tidy()` where appropriate to avoid tensor memory leaks.
- Dispose tensors after inference.
- Input tensor shape: `[1, 28, 28, 1]`.
- Output should be converted to a 28 × 28 grayscale image.
- Clamp output to `[0, 1]` for rendering.
- Do not apply a second denoising algorithm or image filter after model inference.
- The “Reconstructed” card must show the actual neural-network output.

Pseudo-flow:

```ts
const model = await loadModel();
const input = tf.tensor4d(noisyPixels, [1, 28, 28, 1]);
const prediction = model.predict(input) as tf.Tensor;
const output = await prediction.data();
// Convert output values to a 28 × 28 grayscale preview.
input.dispose();
prediction.dispose();
```

Use safe disposal even if inference throws. Confirm the output shape at runtime and show a helpful error if it is not `[1, 28, 28, 1]`.

Use the TensorFlow.js CPU backend as a reliable fallback if WebGL is unavailable. Do not block the entire UI while the model loads; allow the user to explore samples and show that inference is not ready yet.

## 10. Application state and interaction behaviour

Create a clear state model:
- `selectedSource`: sample | drawing | upload
- `originalPixels`: canonical clean 28 × 28 pixels
- `noisyPixels`: generated noisy pixels
- `reconstructedPixels`: model output
- `noiseSigma`: current noise level
- `modelStatus`: loading | ready | error
- `inferenceStatus`: idle | processing | success | error

Expected interaction:
1. User chooses sample, draws a digit, or uploads an image.
2. App preprocesses it and updates the original preview.
3. User adjusts noise amount.
4. User clicks “Run denoising”.
5. App generates noisy pixels and stores that exact array.
6. App runs TensorFlow.js inference on that array.
7. App displays Original, Noisy input, and Reconstructed results.
8. User can regenerate noise and run again.
9. Changing the selected source clears stale results.
10. Changing the noise slider should not mutate the original or an already displayed result until the user runs again.

## 11. Accessibility and quality

- Use semantic HTML and accessible labels.
- All tabs and buttons must be keyboard accessible.
- Add visible focus rings.
- Use `aria-live` for model and inference status updates.
- Avoid colour-only status indicators.
- Add useful validation messages.
- Keep components small and typed.
- Avoid `any` unless justified.
- Add comments for non-obvious ML preprocessing logic.
- Do not leave non-functional controls or fake progress bars.
- Do not use placeholder model output or a hard-coded reconstruction.

## 12. Netlify deployment

Configure Vite for static deployment.

Create `netlify.toml`:

```toml
[build]
  command = "npm run build"
  publish = "dist"

[[redirects]]
  from = "/*"
  to = "/index.html"
  status = 200
```

Ensure:
- `npm run build` succeeds.
- `npm run preview` can preview the production build locally.
- Model JSON and weight shards are included in the deployed `dist/models/...` path.
- Sample PNG files are included in `dist/samples/...`.
- The model fetch uses a root-relative path that works on Netlify.
- No secrets or API keys are required.
- No server-side filesystem paths are used in browser code.
- Check Netlify's deployed browser console and network tab for model-loading errors.

## 13. README requirements

Write a useful README that covers:
1. What the app does.
2. The model's expected input and output.
3. Prerequisites (Node.js/npm and Python environment for conversion only).
4. Where to place the supplied `.h5` file.
5. How to install frontend dependencies.
6. How to convert the H5 model to TensorFlow.js.
7. How to validate conversion.
8. How to run locally.
9. How to build and preview production.
10. How to deploy to Netlify using Git integration or Netlify CLI.
11. Troubleshooting: model not found, conversion compatibility, WebGL failure, blank output, and wrong image polarity.

## 14. Acceptance criteria

The task is complete only when all of these are true:

- [ ] App starts locally using documented commands.
- [ ] All ten sample digits can be selected.
- [ ] Drawing works with mouse and touch.
- [ ] Upload accepts supported image types and rejects invalid/oversized files with a clear message.
- [ ] Uploaded image preprocessing produces a visible 28 × 28 preview.
- [ ] Invert option works.
- [ ] Noise slider changes the noise level.
- [ ] Regenerate noise creates a new noisy image.
- [ ] “Run denoising” calls the actual converted supplied model.
- [ ] Original, noisy, and reconstructed images are shown side by side.
- [ ] Model loading and inference errors are handled.
- [ ] Tensor memory is disposed correctly.
- [ ] Mobile layout is usable.
- [ ] Production build succeeds.
- [ ] Netlify configuration is present.
- [ ] README explains model conversion and deployment.
- [ ] No mock reconstruction, fake inference, or hidden remote API is used.

## 15. Build sequence for Antigravity

Work in this order and report progress:
1. Inspect the repository and supplied model file. Do not overwrite unrelated user files.
2. Scaffold the React + TypeScript + Vite application.
3. Implement preprocessing, canvas, and Gaussian noise utilities first.
4. Add unit tests for preprocessing and noise.
5. Implement TensorFlow.js model loading and inference.
6. Build the sample, drawing, upload, noise-control, and result components.
7. Add responsive styling and accessibility.
8. Add conversion/validation scripts and README.
9. Run tests, TypeScript checks, and production build.
10. Fix all errors and provide exact local-run and Netlify-deployment instructions.

At the end, provide:
- The final project tree.
- The exact commands to run locally.
- The exact steps to convert the `.h5` model.
- The exact Netlify deployment steps.
- Any conversion or model-validation limitations discovered.

**Engineering judgement:** Do not pretend the app is fully functional if model conversion has not been completed. If the converted `model.json` and weight shards are missing, the UI may run in a clearly labelled setup state, but inference must show a real actionable model-not-ready error rather than fabricated results.

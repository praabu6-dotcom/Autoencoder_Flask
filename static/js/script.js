const input = document.querySelector("#image-input");
const dropzone = document.querySelector("#dropzone");
const title = document.querySelector("#drop-title");
const subtitle = document.querySelector("#drop-subtitle");
const preview = document.querySelector("#file-preview");
const sampleOptions = document.querySelectorAll(".sample-option");
const digitCanvas = document.querySelector("#digit-canvas");
const clearDrawingButton = document.querySelector("#clear-drawing");
const useDrawingButton = document.querySelector("#use-drawing");
const form = document.querySelector("#upload-form");
const submitButton = document.querySelector("#submit-button");
const submitStatus = document.querySelector("#submit-status");

function showFile(file) {
  if (!file) return;
  title.textContent = file.name;
  subtitle.textContent = `${(file.size / (1024 * 1024)).toFixed(2)} MB · processing`;
  preview.textContent = "✓";
  dropzone.classList.add("has-file");
}

function submitImage(file) {
  showFile(file);
  if (form) form.requestSubmit();
}

async function sampleAsFile(sampleUrl) {
  const image = new Image();
  image.src = sampleUrl;
  await image.decode();

  const canvas = document.createElement("canvas");
  canvas.width = image.naturalWidth;
  canvas.height = image.naturalHeight;
  const context = canvas.getContext("2d");
  if (!context) throw new Error("Could not prepare the sample image.");
  context.drawImage(image, 0, 0);

  const blob = await new Promise((resolve) => canvas.toBlob(resolve, "image/png"));
  if (!blob) throw new Error("Could not prepare the sample image.");
  return new File([blob], "sample-digit.png", { type: "image/png" });
}

async function selectSample(sampleUrl) {
  const file = await sampleAsFile(sampleUrl);
  const transfer = new DataTransfer();
  transfer.items.add(file);
  input.files = transfer.files;
  submitImage(file);
}

function drawCanvasPoint(event) {
  const bounds = digitCanvas.getBoundingClientRect();
  return {
    x: (event.clientX - bounds.left) * (digitCanvas.width / bounds.width),
    y: (event.clientY - bounds.top) * (digitCanvas.height / bounds.height),
  };
}

if (input && dropzone) {
  input.addEventListener("change", () => submitImage(input.files[0]));
  for (const option of sampleOptions) {
    option.addEventListener("click", () => selectSample(option.dataset.sampleUrl));
    const sampleImage = option.querySelector(".sample-image");
    if (sampleImage) {
      sampleImage.addEventListener("dragstart", (event) => {
        event.dataTransfer.setData("application/x-quietpixel-sample", option.dataset.sampleUrl);
        event.dataTransfer.effectAllowed = "copy";
      });
    }
  }
  if (digitCanvas && clearDrawingButton && useDrawingButton) {
    const context = digitCanvas.getContext("2d");
    if (context) {
      context.fillStyle = "#171c19";
      context.fillRect(0, 0, digitCanvas.width, digitCanvas.height);
      context.strokeStyle = "#f3f5ef";
      context.lineWidth = 17;
      context.lineCap = "round";
      context.lineJoin = "round";

      digitCanvas.addEventListener("pointerdown", (event) => {
        event.preventDefault();
        digitCanvas.setPointerCapture(event.pointerId);
        const point = drawCanvasPoint(event);
        context.beginPath();
        context.moveTo(point.x, point.y);
        context.lineTo(point.x + 0.1, point.y + 0.1);
        context.stroke();
        useDrawingButton.disabled = false;
      });
      digitCanvas.addEventListener("pointermove", (event) => {
        if (!digitCanvas.hasPointerCapture(event.pointerId)) return;
        const point = drawCanvasPoint(event);
        context.lineTo(point.x, point.y);
        context.stroke();
      });
      digitCanvas.addEventListener("pointerup", () => context.closePath());
      digitCanvas.addEventListener("pointercancel", () => context.closePath());

      clearDrawingButton.addEventListener("click", () => {
        context.fillStyle = "#171c19";
        context.fillRect(0, 0, digitCanvas.width, digitCanvas.height);
        useDrawingButton.disabled = true;
      });
      useDrawingButton.addEventListener("click", async () => {
        const blob = await new Promise((resolve) => digitCanvas.toBlob(resolve, "image/png"));
        if (!blob) throw new Error("Could not prepare your drawing.");
        const file = new File([blob], "drawn-digit.png", { type: "image/png" });
        const transfer = new DataTransfer();
        transfer.items.add(file);
        input.files = transfer.files;
        submitImage(file);
      });
    }
  }
  if (form && submitButton) {
    form.addEventListener("submit", () => {
      submitButton.disabled = true;
      submitButton.setAttribute("aria-busy", "true");
      const label = submitButton.querySelector(".button-label");
      const arrow = submitButton.querySelector(".button-arrow");
      if (label) label.textContent = "Reconstructing image...";
      if (arrow) arrow.textContent = "";
      if (submitStatus) {
        submitStatus.textContent = "Uploading and processing. This may take a few seconds.";
      }
    });
  }
  for (const eventName of ["dragenter", "dragover"]) {
    dropzone.addEventListener(eventName, (event) => {
      event.preventDefault();
      dropzone.classList.add("is-dragging");
    });
  }
  for (const eventName of ["dragleave", "drop"]) {
    dropzone.addEventListener(eventName, (event) => {
      event.preventDefault();
      dropzone.classList.remove("is-dragging");
    });
  }
  dropzone.addEventListener("drop", (event) => {
    const [file] = event.dataTransfer.files;
    if (!file) {
      const sampleUrl = event.dataTransfer.getData("application/x-quietpixel-sample");
      if (sampleUrl) {
        selectSample(sampleUrl);
      }
      return;
    }
    const transfer = new DataTransfer();
    transfer.items.add(file);
    input.files = transfer.files;
    submitImage(file);
  });
}

// Step 1 goal: show the live rear camera on the iPhone and an fps counter.
// Step 2 (test): send frames to the laptop's detection server and draw the boxes.
// Every later stage hangs off this loop.
import { detectFrame, type Detection } from "./detect/remote";

const video = document.getElementById("video") as HTMLVideoElement;
const overlay = document.getElementById("overlay") as HTMLCanvasElement;
const hud = document.getElementById("hud") as HTMLDivElement;
const startBtn = document.getElementById("start") as HTMLButtonElement;
const msg = document.getElementById("msg") as HTMLDivElement;
const shotBtn = document.getElementById("shot") as HTMLButtonElement;
const review = document.getElementById("review") as HTMLDivElement;
const reviewImg = document.getElementById("reviewImg") as HTMLImageElement;
const saveBtn = document.getElementById("saveBtn") as HTMLButtonElement;
const discardBtn = document.getElementById("discardBtn") as HTMLButtonElement;
let detectInfo = "";

function showError(text: string): void {
  msg.textContent = text;
}

async function startCamera(): Promise<void> {
  // The camera API only exists on secure (HTTPS) pages. If it is missing,
  // say so clearly instead of failing silently.
  if (!navigator.mediaDevices?.getUserMedia) {
    showError("Camera API unavailable. Are you on https:// ? (isSecureContext = " + window.isSecureContext + ")");
    return;
  }
  try {
    const stream = await navigator.mediaDevices.getUserMedia({
      // "environment" = the rear camera. Not "exact" so the laptop webcam still works for testing.
      video: { facingMode: "environment", width: { ideal: 1280 }, height: { ideal: 720 } },
      audio: false,
    });
    video.srcObject = stream;
    await video.play();
    startBtn.remove();
    shotBtn.hidden = false; // the shutter only makes sense once the camera runs
    requestAnimationFrame(loop);
    void detectLoop();
  } catch (err) {
    showError("Camera error: " + (err as Error).name + " - " + (err as Error).message);
  }
}

// Frame loop: runs once per screen refresh. We count frames to show fps.
let frameCount = 0; // not "frames": that name is already a browser global (window.frames)
let lastReport = performance.now();

function loop(now: number): void {
  // Keep the overlay canvas the same pixel size as the video, so later we can
  // draw boxes and rays in the video's own coordinates.
  if (video.videoWidth && overlay.width !== video.videoWidth) {
    overlay.width = video.videoWidth;
    overlay.height = video.videoHeight;
  }

  frameCount++;
  if (now - lastReport >= 1000) {
    hud.textContent = `${video.videoWidth}x${video.videoHeight}  ${frameCount} fps  ${detectInfo}`;
    frameCount = 0;
    lastReport = now;
  }
  requestAnimationFrame(loop);
}

// Step 2 (test): ask the laptop's model what it sees, one frame at a time (never two requests at once),
// and draw the boxes. Lower the threshold with ?conf=0.15 in the address if too few boxes show up.
const conf = Number(new URLSearchParams(location.search).get("conf") ?? "0.25") || 0.25;
let rounds = 0; // detection rounds in the current second
let lastDetect = performance.now();

async function detectLoop(): Promise<void> {
  const ctx = overlay.getContext("2d")!;
  for (;;) {
    try {
      const r = await detectFrame(video, conf);
      const k = video.videoWidth / r.w; // boxes are in the sent frame's pixels
      ctx.clearRect(0, 0, overlay.width, overlay.height);
      drawBoxes(ctx, r.boxes, k, overlay.width);
      rounds++;
      const now = performance.now();
      if (now - lastDetect >= 1000) {
        showError("");
        detectInfo = `${r.boxes.length} pieces · model ${r.ms} ms · ${rounds} det/s · conf ${conf}`;
        rounds = 0;
        lastDetect = now;
      }
    } catch (err) {
      showError("Detection error: " + (err as Error).message + " (is serve_detect.py running?)");
      await new Promise((resolve) => setTimeout(resolve, 1000));
    }
  }
}

// Draws the boxes on any canvas. k scales the model's pixels to this canvas; width sets line and text size.
// Used for the live overlay and for the annotated copy of a captured photo.
function drawBoxes(ctx: CanvasRenderingContext2D, boxes: Detection[], k: number, width: number): void {
  ctx.lineWidth = Math.max(2, width / 300);
  ctx.font = `${Math.max(14, Math.round(width / 45))}px sans-serif`;
  for (const b of boxes) {
    ctx.strokeStyle = "#ff2dd4";
    ctx.strokeRect(b.x1 * k, b.y1 * k, (b.x2 - b.x1) * k, (b.y2 - b.y1) * k);
    const label = `${b.name} ${b.conf.toFixed(2)}`;
    const w = ctx.measureText(label).width + 8;
    ctx.fillStyle = "#ff2dd4";
    ctx.fillRect(b.x1 * k, b.y1 * k - 22, w, 22);
    ctx.fillStyle = "#fff";
    ctx.fillText(label, b.x1 * k + 4, b.y1 * k - 5);
  }
}

// ---- Capture: take a picture, look at it, then save it to the phone. ----
// Two taps on purpose. iPhone Safari only opens the share sheet (which has "Save Image") straight after a tap,
// and detection takes a moment, so: tap 1 = freeze + detect + preview, tap 2 (Save) = open the share sheet.
let pending: File[] = []; // files waiting to be saved: the annotated picture and the clean original
let previewUrl = "";

function toBlob(canvas: HTMLCanvasElement): Promise<Blob> {
  return new Promise((resolve, reject) =>
    canvas.toBlob((b) => (b ? resolve(b) : reject(new Error("could not encode picture"))), "image/jpeg", 0.92),
  );
}

async function capture(): Promise<void> {
  if (!video.videoWidth) return;
  shotBtn.disabled = true;
  try {
    // 1. Freeze the current camera frame at full resolution (not the 640 px copy the model gets).
    const raw = document.createElement("canvas");
    raw.width = video.videoWidth;
    raw.height = video.videoHeight;
    raw.getContext("2d")!.drawImage(video, 0, 0);

    // 2. Copy it and draw the model's boxes on the copy. We run the model on this exact frame,
    //    so the boxes belong to this picture even if the phone has moved since.
    const shown = document.createElement("canvas");
    shown.width = raw.width;
    shown.height = raw.height;
    const sctx = shown.getContext("2d")!;
    sctx.drawImage(raw, 0, 0);
    let detected = false;
    try {
      const r = await detectFrame(raw, conf);
      drawBoxes(sctx, r.boxes, raw.width / r.w, raw.width);
      detected = true;
    } catch (err) {
      showError("No boxes on this picture: " + (err as Error).message); // the clean original is still saved
    }

    // 3. Name the files by local time so they sort in the order taken. conf is in the name for later evaluation.
    const d = new Date();
    const p = (n: number) => String(n).padStart(2, "0");
    const stamp = `${d.getFullYear()}${p(d.getMonth() + 1)}${p(d.getDate())}_${p(d.getHours())}${p(d.getMinutes())}${p(d.getSeconds())}`;
    const rawFile = new File([await toBlob(raw)], `lego_${stamp}_raw.jpg`, { type: "image/jpeg" });
    const shownBlob = await toBlob(shown);
    pending = [rawFile];
    if (detected) {
      pending.unshift(new File([shownBlob], `lego_${stamp}_det_conf${conf}.jpg`, { type: "image/jpeg" }));
    }

    // 4. Show the preview with Save / Discard.
    if (previewUrl) URL.revokeObjectURL(previewUrl);
    previewUrl = URL.createObjectURL(shownBlob);
    reviewImg.src = previewUrl;
    review.hidden = false;
  } catch (err) {
    showError("Capture failed: " + (err as Error).message);
  } finally {
    shotBtn.disabled = false;
  }
}

function closeReview(): void {
  review.hidden = true;
  pending = [];
}

// Fallback when the share sheet is not available: normal file downloads (iPhone puts them in Files > Downloads).
function downloadAll(): void {
  for (const f of pending) {
    const a = document.createElement("a");
    a.href = URL.createObjectURL(f);
    a.download = f.name;
    a.click();
    setTimeout(() => URL.revokeObjectURL(a.href), 10000);
  }
}

async function save(): Promise<void> {
  // The share sheet has "Save Image" (goes to Photos) and AirDrop, Files, etc. Both pictures go in one sheet.
  if (navigator.canShare?.({ files: pending })) {
    try {
      await navigator.share({ files: pending, title: "Kuantum Briqs capture" });
      closeReview();
    } catch (err) {
      // AbortError = you closed the sheet without saving: stay on the preview so you can try again.
      if ((err as Error).name !== "AbortError") {
        showError("Share failed (" + (err as Error).name + "), downloading instead.");
        downloadAll();
        closeReview();
      }
    }
  } else {
    downloadAll();
    closeReview();
  }
}

shotBtn.addEventListener("click", () => void capture());
saveBtn.addEventListener("click", () => void save());
discardBtn.addEventListener("click", closeReview);

hud.textContent = "secure context: " + window.isSecureContext;
// Camera start must come from a user tap on iOS (a Safari rule), hence the button.
startBtn.addEventListener("click", startCamera);

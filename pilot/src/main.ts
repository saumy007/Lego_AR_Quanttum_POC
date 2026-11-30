// Step 1 goal: show the live rear camera on the iPhone and an fps counter.
// Step 2 (test): send frames to the laptop's detection server and draw the boxes.
// Every later stage hangs off this loop.
import { detectFrame } from "./detect/remote";

const video = document.getElementById("video") as HTMLVideoElement;
const overlay = document.getElementById("overlay") as HTMLCanvasElement;
const hud = document.getElementById("hud") as HTMLDivElement;
const startBtn = document.getElementById("start") as HTMLButtonElement;
const msg = document.getElementById("msg") as HTMLDivElement;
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
      ctx.lineWidth = Math.max(2, overlay.width / 300);
      ctx.font = `${Math.max(14, Math.round(overlay.width / 45))}px sans-serif`;
      for (const b of r.boxes) {
        ctx.strokeStyle = "#ff2dd4";
        ctx.strokeRect(b.x1 * k, b.y1 * k, (b.x2 - b.x1) * k, (b.y2 - b.y1) * k);
        const label = `${b.name} ${b.conf.toFixed(2)}`;
        const w = ctx.measureText(label).width + 8;
        ctx.fillStyle = "#ff2dd4";
        ctx.fillRect(b.x1 * k, b.y1 * k - 22, w, 22);
        ctx.fillStyle = "#fff";
        ctx.fillText(label, b.x1 * k + 4, b.y1 * k - 5);
      }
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

hud.textContent = "secure context: " + window.isSecureContext;
// Camera start must come from a user tap on iOS (a Safari rule), hence the button.
startBtn.addEventListener("click", startCamera);

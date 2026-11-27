// Step 1 goal: show the live rear camera on the iPhone and an fps counter.
// Nothing else yet. Every later stage hangs off this loop.

const video = document.getElementById("video") as HTMLVideoElement;
const overlay = document.getElementById("overlay") as HTMLCanvasElement;
const hud = document.getElementById("hud") as HTMLDivElement;
const startBtn = document.getElementById("start") as HTMLButtonElement;
const msg = document.getElementById("msg") as HTMLDivElement;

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
    hud.textContent = `${video.videoWidth}x${video.videoHeight}  ${frameCount} fps`;
    frameCount = 0;
    lastReport = now;
  }
  requestAnimationFrame(loop);
}

hud.textContent = "secure context: " + window.isSecureContext;
// Camera start must come from a user tap on iOS (a Safari rule), hence the button.
startBtn.addEventListener("click", startCamera);

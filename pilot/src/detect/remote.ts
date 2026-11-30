// Sends one camera frame to the laptop's detection server and returns the boxes.
// The page is served over HTTPS, so it calls the SAME origin ("/detect"); the Vite dev server forwards that to
// the Python server (see vite.config.ts). The boxes come back in pixels of the frame we sent.

export interface Detection {
  name: string;
  conf: number;
  x1: number;
  y1: number;
  x2: number;
  y2: number;
}

export interface DetectResult {
  w: number; // size of the frame the boxes refer to
  h: number;
  ms: number; // time the model took on the laptop
  boxes: Detection[];
}

const SEND_WIDTH = 640; // the model works at 640 px; sending more only costs time
const scratch = document.createElement("canvas");

// `source` is the live <video>, or a canvas holding a frozen frame (used by the capture button, so the
// boxes saved with a photo belong to exactly that photo).
export async function detectFrame(source: HTMLVideoElement | HTMLCanvasElement, conf: number): Promise<DetectResult> {
  const sw = source instanceof HTMLVideoElement ? source.videoWidth : source.width;
  const sh = source instanceof HTMLVideoElement ? source.videoHeight : source.height;
  const scale = Math.min(1, SEND_WIDTH / sw);
  scratch.width = Math.round(sw * scale);
  scratch.height = Math.round(sh * scale);
  scratch.getContext("2d")!.drawImage(source, 0, 0, scratch.width, scratch.height);
  const blob: Blob = await new Promise((resolve, reject) =>
    scratch.toBlob((b) => (b ? resolve(b) : reject(new Error("could not encode frame"))), "image/jpeg", 0.8),
  );
  const res = await fetch(`/detect?conf=${conf}`, { method: "POST", body: blob });
  const json = await res.json();
  if (!res.ok) throw new Error(json.error ?? `server answered ${res.status}`);
  return json as DetectResult;
}

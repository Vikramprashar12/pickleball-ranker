import { api } from "./api.js";

const CHUNK_MS = 10_000;
const BITRATE = 8_000_000;
const FORMATS = [
  "video/webm;codecs=h264",
  "video/mp4;codecs=avc1.640028",
  "video/mp4",
  "video/webm;codecs=vp9",
  "video/webm",
];

export async function openCamera() {
  if (!navigator.mediaDevices?.getUserMedia || !window.MediaRecorder) {
    throw new Error(
      window.isSecureContext
        ? "This browser can't record video. Try Safari or Chrome"
        : "The camera only works over HTTPS. Open this page with an https:// address",
    );
  }
  try {
    return await navigator.mediaDevices.getUserMedia({
      audio: false,
      video: {
        facingMode: "environment",
        width: { ideal: 1920 },
        height: { ideal: 1080 },
        frameRate: { ideal: 60 },
      },
    });
  } catch (e) {
    throw new Error(
      e.name === "NotAllowedError"
        ? "Camera access is blocked. Allow it in the browser's site settings and reload"
        : "No camera was found",
    );
  }
}

function makeRecorder(stream) {
  const mimeType = FORMATS.find((f) => MediaRecorder.isTypeSupported(f));
  return new MediaRecorder(stream, { mimeType, videoBitsPerSecond: BITRATE });
}

/** Record one short clip and return it whole. */
export function recordClip(stream, ms) {
  return new Promise((resolve, reject) => {
    const recorder = makeRecorder(stream);
    const pieces = [];
    recorder.ondataavailable = (e) => e.data.size && pieces.push(e.data);
    recorder.onerror = () => reject(new Error("Recording stopped unexpectedly"));
    recorder.onstop = () => resolve(new Blob(pieces, { type: recorder.mimeType }));
    recorder.start();
    setTimeout(() => recorder.state !== "inactive" && recorder.stop(), ms);
  });
}

/**
 * Records a session and uploads it in chunks as it goes. Failed chunks are retried until they get
 * through, and each is dropped from memory once the server has it.
 */
export class SessionRecorder {
  constructor(sessionId, onChange) {
    this.sessionId = sessionId;
    this.onChange = onChange;
    this.counts = []; // chunks recorded in each part
    this.waiting = [];
    this.offline = false;
    this.fatal = null;
    this.recorder = null;
    this.sending = null;
  }

  get recording() {
    return this.recorder?.state === "recording";
  }

  /** Starts a new part. Call again with a fresh stream if the camera was interrupted. */
  start(stream) {
    const part = this.counts.push(0) - 1;
    const recorder = makeRecorder(stream);
    recorder.ondataavailable = (e) => {
      if (!e.data.size) return;
      this.waiting.push({ part, index: this.counts[part]++, blob: e.data });
      this.sending ??= this.#send().finally(() => (this.sending = null));
      this.onChange();
    };
    this.stopped = new Promise((resolve) => {
      recorder.onstop = () => {
        resolve();
        this.onChange();
      };
    });
    stream.getVideoTracks()[0].addEventListener("ended", () => {
      if (recorder.state !== "inactive") recorder.stop();
    });
    recorder.start(CHUNK_MS);
    this.recorder = recorder;
  }

  async stop() {
    if (this.recorder && this.recorder.state !== "inactive") this.recorder.stop();
    await this.stopped;
    while (this.sending) await this.sending;
    if (this.fatal) throw this.fatal;
  }

  async #send() {
    let delay = 1000;
    while (this.waiting.length) {
      const { part, index, blob } = this.waiting[0];
      try {
        await api(
          "PUT",
          `/sessions/${this.sessionId}/parts/${part}/chunks/${index}`,
          blob,
          { "Content-Type": blob.type.split(";")[0] },
        );
        this.waiting.shift();
        this.offline = false;
        delay = 1000;
      } catch (e) {
        if (e.status >= 400 && e.status < 500 && e.status !== 408 && e.status !== 429) {
          this.fatal = e; // retrying can't help
          this.onChange();
          return;
        }
        this.offline = true;
        this.onChange();
        await new Promise((r) => setTimeout(r, delay));
        delay = Math.min(delay * 2, 30_000);
      }
      this.onChange();
    }
  }
}

/** Keep the screen on. Phones drop the lock when the page is hidden, so take it again after. */
export function keepAwake() {
  let lock = null;
  const take = async () => {
    if (document.visibilityState !== "visible") return;
    lock = await navigator.wakeLock?.request("screen").catch(() => null);
  };
  take();
  document.addEventListener("visibilitychange", take);
  return () => {
    document.removeEventListener("visibilitychange", take);
    lock?.release();
  };
}

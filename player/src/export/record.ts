/** Record the 3D canvas to a video clip (MP4 where the browser can, WebM otherwise). */
export function recordCanvas(canvas: HTMLCanvasElement, seconds: number, name: string): Promise<void> {
  const types = ["video/mp4;codecs=avc1", "video/webm;codecs=vp9", "video/webm"];
  const mimeType = types.find((t) => MediaRecorder.isTypeSupported(t)) ?? "video/webm";
  const stream = canvas.captureStream(60);
  const rec = new MediaRecorder(stream, { mimeType, videoBitsPerSecond: 12_000_000 });
  const chunks: Blob[] = [];
  rec.ondataavailable = (e) => e.data.size && chunks.push(e.data);
  return new Promise((resolve) => {
    rec.onstop = () => {
      const ext = mimeType.startsWith("video/mp4") ? "mp4" : "webm";
      download(new Blob(chunks, { type: mimeType }), `${name}.${ext}`);
      resolve();
    };
    rec.start();
    setTimeout(() => rec.stop(), seconds * 1000);
  });
}

export function screenshot(canvas: HTMLCanvasElement, name: string) {
  canvas.toBlob((b) => b && download(b, `${name}.png`), "image/png");
}

export function download(blob: Blob, filename: string) {
  const a = document.createElement("a");
  a.href = URL.createObjectURL(blob);
  a.download = filename;
  a.click();
  setTimeout(() => URL.revokeObjectURL(a.href), 2000);
}

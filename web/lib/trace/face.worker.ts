/** Looks for faces beside everything else, so that the picture never waits for it. Gets 128 by 128 pixels, answers with where. */
import { Faces } from "./faces";

const net = fetch("/mp/face/short.bin").then((r) => { if (!r.ok) throw new Error("the face finder did not load"); return r.arrayBuffer(); }).then((b) => new Faces(b));
net.then(() => postMessage("ready"), () => postMessage("failed"));
onmessage = async (e: MessageEvent<Uint8ClampedArray>) => {
  const px = e.data, x = new Float32Array((px.length / 4) * 3);
  for (let i = 0, j = 0; i < px.length; i += 4) { x[j++] = px[i] / 127.5 - 1; x[j++] = px[i + 1] / 127.5 - 1; x[j++] = px[i + 2] / 127.5 - 1; }
  try { postMessage((await net).find(x)); } catch { /* it has already said so */ }
};
export {};

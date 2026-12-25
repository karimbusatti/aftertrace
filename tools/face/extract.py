"""Takes MediaPipe's short-range face finder (Apache 2.0) apart into what web/lib/trace/faces.ts reads:
four bytes for the length of the list, the list of steps as JSON, then the numbers as 16-bit floats.
  backend/venv/bin/python tools/face/extract.py web/public/mp/face/short.bin"""
import json, os, struct, sys, numpy as np, mediapipe
from mediapipe.tasks.metadata import schema_py_generated as S

path = os.path.join(os.path.dirname(mediapipe.__file__), "modules/face_detection/face_detection_short_range.tflite")
m = S.ModelT.InitFromObj(S.Model.GetRootAsModel(open(path, "rb").read(), 0)); g = m.subgraphs[0]
names = {v: k for k, v in vars(S.BuiltinOperator).items() if isinstance(v, int)}
data, steps, blob, at = {}, [], [], 0

def raw(i, kind):
    return np.frombuffer(bytes(m.buffers[g.tensors[i].buffer].data), kind).reshape(g.tensors[i].shape)

def put(a):
    global at
    here = at; blob.append(a.astype(np.float16).ravel()); at += a.size; return here

for o in g.operators:
    c = m.operatorCodes[o.opcodeIndex]; n = names[max(c.builtinCode, c.deprecatedBuiltinCode)]; i, out, p = list(o.inputs), o.outputs[0], o.builtinOptions
    size = [int(v) for v in g.tensors[out].shape[1:]]
    if n == "DEQUANTIZE": data[out] = raw(i[0], np.float16)
    elif n in ("CONV_2D", "DEPTHWISE_CONV_2D"):
        w = data[i[1]]; k = int(w.shape[1]); assert p.fusedActivationFunction == 0 and p.strideH == p.strideW and w.shape[1] == w.shape[2]
        steps.append(["deep" if n[0] == "D" else "conv", int(i[0]), int(out), size, k, int(p.strideH), put(w), put(data[i[2]])])
    elif n == "RELU": steps.append(["relu", int(i[0]), int(out), size])
    elif n == "ADD": assert p.fusedActivationFunction == 0; steps.append(["add", int(i[0]), int(out), size, int(i[1])])
    elif n == "PAD": q = raw(i[1], np.int32); assert q[:3].sum() == 0 and q[3][0] == 0; steps.append(["pad", int(i[0]), int(out), size])
    elif n == "MAX_POOL_2D": assert p.filterHeight == p.filterWidth == p.strideH == p.strideW == 2; steps.append(["pool", int(i[0]), int(out), size])
    elif n == "RESHAPE": steps.append(["same", int(i[0]), int(out), size])
    elif n == "CONCATENATION": steps.append(["join", int(i[0]), int(out), size, int(i[1])])
    else: raise SystemExit(f"unknown step {n}")
head = json.dumps({"input": int(g.inputs[0]), "boxes": int(g.outputs[0]), "scores": int(g.outputs[1]), "steps": steps}, separators=(",", ":")).encode(); head += b" " * (-len(head) % 4)
with open(sys.argv[1], "wb") as f: f.write(struct.pack("<I", len(head)) + head + np.concatenate(blob).tobytes())
print("steps", len(steps), "numbers", at, "bytes", os.path.getsize(sys.argv[1]))

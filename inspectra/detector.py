"""Check 3: YOLO, which gives a defect its name. Uses the fastest engine the computer has."""
import json
from pathlib import Path
import cv2
import numpy as np


def letterbox(img, size):
    """Fits a picture into the square input. Returns the input, the scale, and the borders."""
    h, w = img.shape[:2]
    s = size / max(h, w)
    nh, nw = round(h * s), round(w * s)
    top, left = (size - nh) // 2, (size - nw) // 2
    canvas = np.full((size, size, 3), 114, np.uint8)
    canvas[top:top + nh, left:left + nw] = cv2.resize(img, (nw, nh), interpolation=cv2.INTER_LINEAR)
    return cv2.dnn.blobFromImage(canvas, 1 / 255, swapRB=True), s, left, top


def ort_session(path, threads, cache=None):
    """ONNX Runtime: TensorRT or CUDA on a Jetson, otherwise the processor."""
    import onnxruntime as ort
    o = ort.SessionOptions()
    o.intra_op_num_threads, o.inter_op_num_threads = threads, 1
    o.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
    o.add_session_config_entry("session.intra_op.allow_spinning", "0")     # waiting threads must not eat a core
    have, use = ort.get_available_providers(), []
    if "TensorrtExecutionProvider" in have:
        cache = Path(cache or Path(path).parent / "tensorrt"); cache.mkdir(parents=True, exist_ok=True)
        # The first start builds the engine and takes minutes; later starts read it from the cache.
        use.append(("TensorrtExecutionProvider", {"trt_fp16_enable": "1", "trt_engine_cache_enable": "1", "trt_engine_cache_path": str(cache)}))
    if "CUDAExecutionProvider" in have: use.append("CUDAExecutionProvider")
    return ort.InferenceSession(str(path), o, providers=[*use, "CPUExecutionProvider"])


class OnnxEngine:
    def __init__(self, path, threads):
        self.net = ort_session(path, threads)
        self.name, self.input = self.net.get_providers()[0].replace("ExecutionProvider", ""), self.net.get_inputs()[0].name

    def __call__(self, x): return self.net.run(None, {self.input: x})[0][0]


class NcnnEngine:
    name = "NCNN"

    def __init__(self, folder, threads):
        import ncnn
        self.ncnn, self.net = ncnn, ncnn.Net()
        self.net.opt.num_threads = threads
        self.net.opt.use_vulkan_compute = False
        if self.net.load_param(str(folder / "model.ncnn.param")) or self.net.load_model(str(folder / "model.ncnn.bin")):
            raise RuntimeError("The NCNN model does not load")

    def __call__(self, x):
        ex = self.net.create_extractor()
        ex.input("in0", self.ncnn.Mat(x[0]).clone())
        return np.array(ex.extract("out0")[1])


def engines(folder):
    """The engines that can run here, best guess first: name -> function that opens it."""
    folder, out = Path(folder), {}
    try:
        import ncnn  # noqa: F401
        if (folder / "model.ncnn.param").exists(): out["ncnn"] = lambda t: NcnnEngine(folder, t)
    except ImportError: pass
    out["onnx"] = lambda t: OnnxEngine(folder / "model.onnx", t)
    if (folder / "model_int8.onnx").exists(): out["int8"] = lambda t: OnnxEngine(folder / "model_int8.onnx", t)
    return out


class Detector:
    def __init__(self, folder, threads=3, engine=None):
        folder = Path(folder)
        self.info = json.loads((folder / "info.json").read_text())
        self.names, self.size = self.info["names"], self.info["imgsz"]
        ways, choice = engines(folder), folder / "engine.json"          # written by the benchmark
        if engine is None and choice.exists(): engine = json.loads(choice.read_text())["engine"]
        self.engine = ways[engine if engine in ways else next(iter(ways))](threads)

    def __call__(self, img, conf=.35, iou=.5):
        x, s, left, top = letterbox(img, self.size)
        p = self.engine(x)                                              # (4 + classes) x n
        sc = p[4:].max(0)
        keep = np.flatnonzero(sc > conf)                                # few survive, so do the rest only on those
        if not len(keep): return []
        p, sc = p[:, keep].T, sc[keep]
        cls = p[:, 4:].argmax(1)
        xywh = np.c_[p[:, :2] - p[:, 2:4] / 2, p[:, 2:4]]
        idx = np.array(cv2.dnn.NMSBoxes((xywh + np.c_[cls * 4096, cls * 0, cls * 0, cls * 0]).tolist(), sc.tolist(), conf, iou)).ravel()
        out = []
        for i in idx.astype(int):
            x0, y0, bw, bh = (xywh[i] - [left, top, 0, 0]) / s
            out.append((self.names[cls[i]], float(sc[i]), (x0, y0, x0 + bw, y0 + bh)))
        return out

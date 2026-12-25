"""Makes the Raspberry Pi formats of a trained model: NCNN and 8-bit ONNX."""
from pathlib import Path
import shutil
import cv2
import numpy as np


def make_ncnn(weights, size):
    """NCNN is written for ARM processors."""
    from ultralytics import YOLO
    d = Path(YOLO(str(weights)).export(format="ncnn", imgsz=size))
    out = []
    for end in ("param", "bin"):
        f = d.parent / f"model.ncnn.{end}"
        if (d / f"model.ncnn.{end}") != f: shutil.copy(d / f"model.ncnn.{end}", f)
        out.append(f)
    return out


def make_int8(onnx, dataset, size, count=120):
    """The output layers stay in full precision: box positions and scores do not survive 8 bits."""
    import onnx as ox
    from onnxruntime.quantization import CalibrationDataReader, CalibrationMethod, QuantFormat, QuantType, quantize_static
    from onnxruntime.quantization.shape_inference import quant_pre_process
    from inspectra.detector import letterbox
    files = sorted((Path(dataset) / "images/train").iterdir())
    files = [files[i] for i in np.linspace(0, len(files) - 1, min(count, len(files))).astype(int)]

    class Reader(CalibrationDataReader):
        def __init__(self): self.it = iter(files)
        def get_next(self):
            f = next(self.it, None)
            return None if f is None else {"images": letterbox(cv2.imread(str(f)), size)[0]}

    onnx = Path(onnx); ready, out = onnx.with_name("prepared.onnx"), onnx.with_name("model_int8.onnx")
    quant_pre_process(str(onnx), str(ready), skip_symbolic_shape=True)
    nodes = [n.name for n in ox.load(str(ready)).graph.node]
    last = max(int(n.split("/model.")[1].split("/")[0]) for n in nodes if "/model." in n)
    keep = [n for n in nodes if f"/model.{last}/" in n]
    quantize_static(str(ready), str(out), Reader(), quant_format=QuantFormat.QDQ, per_channel=True, activation_type=QuantType.QUInt8, weight_type=QuantType.QInt8,
                    nodes_to_exclude=keep, calibrate_method=CalibrationMethod.MinMax)
    ready.unlink()
    return out

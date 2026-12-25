# Running on the Raspberry Pi and the Jetson (edge AI)

Inspection runs completely on the device; no internet is needed. Training runs on a computer with an NVIDIA graphics card or in the cloud.

| Computer | Model | Picture size | Engine |
|---|---|---|---|
| Raspberry Pi | YOLO11n (smallest) | 480 px | NCNN, 8-bit ONNX or ONNX, whichever the benchmark finds fastest |
| Jetson | YOLO11s | 640 px | TensorRT 16-bit on the GPU, through ONNX Runtime |

`device: auto` in `config/default.yaml` recognises the computer. A PC (for the simulator) uses the Jetson model. Each one uses only its own model, which must be approved on the Models page.

## Both devices
1. Copy the project folder without `.venv` and `data`.
2. Install as described below. The authority owner sets a code (`.venv/bin/python -m inspectra.owner`), then approves the device's model on the Models page.
3. Run the benchmark on the device. It times every engine and remembers the fastest:

       .venv/bin/python -m inspectra.benchmark

## Raspberry Pi (64-bit Raspberry Pi OS)
    sudo apt install python3-picamera2
    python3 -m venv --system-site-packages .venv
    .venv/bin/pip install -r requirements.txt -r requirements-pi.txt

Use a heat sink and fan: a hot Pi slows itself down. With 2 GB of memory, open the dashboard from another computer, not on the Pi.
For that, set `server.host` to the Pi's address **only on a network you trust**, because the dashboard has no login.

## Jetson (written for Orin with JetPack 6)
1. `python3 -m venv --system-site-packages .venv && .venv/bin/pip install -r requirements-jetson.txt`
2. Install the `onnxruntime-gpu` wheel that matches your JetPack version, from NVIDIA's Jetson Zoo (linked in the
   [ONNX Runtime TensorRT guide](https://onnxruntime.ai/docs/execution-providers/TensorRT-ExecutionProvider.html)). Users report that a wrong match fails, so check it:

       .venv/bin/python -c "import onnxruntime; print(onnxruntime.get_available_providers())"

   The list must contain `TensorrtExecutionProvider` or `CUDAExecutionProvider`. Otherwise the slow processor is used.
3. Set `closeup.source: csi:0`. Enable PWM on the two light pins with `sudo /opt/nvidia/jetson-io/jetson-io.py`.
4. The first start builds the TensorRT engine and can take several minutes. Later starts are quick.

The original Jetson Nano (JetPack 4, Python 3.6) is too old for this program.

## What was optimised
- The AI checks each grid while the CNC moves to the next one.
- Models and good-card data stay in memory between cards.
- The anomaly check needs one multiplication pass, and its data is stored in 16 bits.
- At most six pictures wait for the AI, so a large card does not fill the memory.
- One processor core stays free on the Pi, so the CNC is never kept waiting.

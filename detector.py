"""YOLO person detector that runs on whatever this computer has: TensorRT on a Jetson, CUDA on an
NVIDIA PC, or the CPU on a laptop / VM. No ROS here, so it can be tested on video files too.

On the Jetson Orin Nano the fastest option by far is a TensorRT engine (FP16). setup_jetson.sh
builds one next to the .pt file, named like `yolo11s_640_fp16.engine`; with engine:=auto (the
default) the detector uses it when it exists and runs on the GPU. Engines are built for one GPU and
one input size: rebuild it (setup_jetson.sh, or export_engine() below) after changing imgsz.
"""

import os

import numpy as np

PERSON = 0  # COCO class id


def resolve_device(device="auto"):
    """'auto' -> 'cuda:0' if an NVIDIA GPU is usable by PyTorch, else 'cpu'."""
    device = str(device or "auto").strip().lower()
    if device not in ("auto", ""):
        return "cuda:0" if device in ("cuda", "gpu", "0") else device
    try:
        import torch
        if torch.cuda.is_available():
            return "cuda:0"
    except Exception:
        pass
    return "cpu"


def engine_path_for(weights, imgsz, half=True):
    stem, _ = os.path.splitext(weights)
    return f"{stem}_{int(imgsz)}_{'fp16' if half else 'fp32'}.engine"


def export_engine(weights, imgsz=640, half=True, workspace=None):
    """Build a TensorRT engine for this GPU (Jetson: takes 5-15 minutes). Returns its path."""
    from ultralytics import YOLO

    target = engine_path_for(weights, imgsz, half)
    kwargs = dict(format="engine", imgsz=int(imgsz), device=0, simplify=True)
    try:
        from ultralytics.cfg import DEFAULT_CFG_DICT
        new_api = "quantize" in DEFAULT_CFG_DICT
    except Exception:
        new_api = False
    if half:
        kwargs.update({"quantize": 16} if new_api else {"half": True})
    if workspace:
        kwargs["workspace"] = workspace
    produced = YOLO(weights).export(**kwargs)
    if produced and os.path.abspath(produced) != os.path.abspath(target):
        os.replace(produced, target)
    return target


class PersonDetector:
    """Detects people (or the classes given). detect(frame) -> (boxes N x 4 [x1, y1, x2, y2] in
    pixels, confidences N, class ids N)."""

    def __init__(self, weights="yolo11s.pt", device="auto", imgsz=640, conf=0.1, iou=0.6,
                 engine="auto", half=True, max_det=100, logger=None, classes=("person",)):
        from ultralytics import YOLO

        self.log = logger or (lambda msg: print(msg))
        self.device = resolve_device(device)
        self.on_gpu = self.device.startswith("cuda")
        self.imgsz = int(imgsz)
        self.conf = float(conf)
        self.iou = float(iou)
        self.max_det = int(max_det)
        self.half = bool(half) and self.on_gpu

        path = weights
        engine = str(engine).lower()
        self.backend = "PyTorch"
        if weights.endswith(".engine"):
            self.backend = "TensorRT"
        elif self.on_gpu and engine in ("auto", "true", "1", "yes"):
            candidate = engine_path_for(weights, self.imgsz, half=True)
            if os.path.exists(candidate):
                path, self.backend, self.half = candidate, "TensorRT", True
            elif engine != "auto":
                self.log(f"Building a TensorRT engine for {weights} at imgsz {self.imgsz}; this takes "
                         "several minutes, once.")
                path, self.backend, self.half = export_engine(weights, self.imgsz, True), "TensorRT", True
            else:
                self.log(f"No TensorRT engine at {candidate}: running {weights} with PyTorch on the GPU. "
                         "Run setup_jetson.sh (or set engine:=true) to build one, it is ~3x faster.")

        self.weights = path
        self.model = YOLO(path, task="detect")
        # FP16 for PyTorch on a GPU. Newer Ultralytics call the option `quantize` (and warn about
        # `half` on every frame); older ones only know `half`. A TensorRT engine has it built in.
        self._precision = {}
        if self.half and self.backend == "PyTorch":
            try:
                from ultralytics.cfg import DEFAULT_CFG_DICT
                self._precision = {"quantize": 16} if "quantize" in DEFAULT_CFG_DICT else {"half": True}
            except Exception:
                self._precision = {"half": True}
        self.name = os.path.splitext(os.path.basename(weights))[0]
        # Classes to detect, by the model's (COCO) names, e.g. ("person", "car"). Unknown names are
        # reported and ignored; with none left, people.
        self.names = {int(k): str(v) for k, v in dict(self.model.names).items()}
        by_name = {v: k for k, v in self.names.items()}
        wanted = [str(c).strip() for c in (classes or ("person",)) if str(c).strip()]
        unknown = [c for c in wanted if c not in by_name]
        if unknown:
            self.log(f"Unknown classes {unknown} ignored. The model knows: {', '.join(self.names.values())}")
        self.class_ids = [by_name[c] for c in wanted if c in by_name] or [PERSON]
        # Warm up (allocates GPU memory and builds kernels), so the first real frame isn't slow.
        self.detect(np.zeros((360, 640, 3), np.uint8))

    def describe(self):
        precision = "FP16" if self.half else "FP32"
        where = "GPU" if self.on_gpu else "CPU"
        return f"{self.name} {self.backend} {precision} on {where}"

    def label(self, class_id):
        """Class name for a class id, e.g. 0 -> "person"."""
        return self.names.get(int(class_id), str(int(class_id)))

    def class_id(self, label):
        """Class id for a class name, e.g. "person" -> 0 ("" if unknown)."""
        return next((k for k, v in self.names.items() if v == label), "")

    def detect(self, frame):
        result = self.model.predict(
            frame,
            imgsz=self.imgsz,
            conf=self.conf,
            iou=self.iou,
            classes=getattr(self, "class_ids", [PERSON]),
            device=self.device,
            max_det=self.max_det,
            verbose=False,
            **self._precision,
        )[0]
        boxes = result.boxes
        if boxes is None or len(boxes) == 0:
            return np.zeros((0, 4), np.float32), np.zeros(0, np.float32), np.zeros(0, np.int32)
        return (boxes.xyxy.cpu().numpy().astype(np.float32),
                boxes.conf.cpu().numpy().astype(np.float32),
                boxes.cls.cpu().numpy().astype(np.int32))

"""Standalone RGB instance segmentation adapter; no torch/training imports required."""

from dataclasses import dataclass
from pathlib import Path
import json
import cv2
import numpy as np

MEAN = np.array([0.485, 0.456, 0.406], np.float32)
STD = np.array([0.229, 0.224, 0.225], np.float32)


@dataclass
class Instance:
    score: float
    bbox: np.ndarray  # original image xyxy pixels
    mask: np.ndarray  # original image HxW bool
    occlusion_score: float
    occluded: bool  # occlusion OR image-boundary truncation
    tracker_id: int | None = None


def prepare_input(rgb):
    if (
        not isinstance(rgb, np.ndarray)
        or rgb.dtype != np.uint8
        or rgb.ndim != 3
        or rgb.shape[2] != 3
    ):
        raise ValueError("Expected HxWx3 uint8 RGB image")
    h, w = rgb.shape[:2]
    if min(h, w) < 1 or h > w:
        raise ValueError(
            "This384x640 model accepts landscape RGB images (height<=width)"
        )
    scale = min(384 / min(h, w), 640 / max(h, w))
    rh, rw = int(h * scale), int(w * scale)
    if rh < 1 or rw < 1:
        raise ValueError("Image aspect ratio too extreme")
    if ((rh + 31) // 32 * 32, (rw + 31) // 32 * 32) != (384, 640):
        raise ValueError(
            "Aspect ratio requires a different ONNX graph. Use1280x720,848x530 or same-aspect landscape input."
        )
    x = (rgb.astype(np.float32) / 255 - MEAN) / STD
    x = cv2.resize(x, (rw, rh), interpolation=cv2.INTER_LINEAR)
    padded = np.zeros((1, 3, 384, 640), np.float32)
    padded[0, :, :rh, :rw] = x.transpose(2, 0, 1)
    return padded, np.array([rh, rw], np.int64)


def paste_mask(mask, box, shape):
    """Match torchvision padded-ROI mask paste, including truncation toward zero."""
    h, w = shape
    mask = np.asarray(mask, np.float32)
    scale = (mask.shape[-1] + 2) / mask.shape[-1]
    box = np.asarray(box, np.float32)
    cx = (box[0] + box[2]) * 0.5
    cy = (box[1] + box[3]) * 0.5
    hw = (box[2] - box[0]) * 0.5 * scale
    hh = (box[3] - box[1]) * 0.5 * scale
    x0, y0, x1, y1 = np.array([cx - hw, cy - hh, cx + hw, cy + hh]).astype(np.int64)
    roi = cv2.resize(
        np.pad(mask, 1),
        (max(int(x1 - x0 + 1), 1), max(int(y1 - y0 + 1), 1)),
        interpolation=cv2.INTER_LINEAR,
    )
    out = np.zeros((h, w), np.float32)
    a, b = max(int(x0), 0), min(int(x1) + 1, w)
    c, d = max(int(y0), 0), min(int(y1) + 1, h)
    if b > a and d > c:
        out[c:d, a:b] = roi[c - y0 : d - y0, a - x0 : b - x0]
    return out


def restore_instances(
    outputs, hw, original_shape, confidence=0.9, occlusion_threshold=0.8
):
    boxes, scores, masks, occ = outputs
    h, w = original_shape
    rh, rw = map(int, hw)
    result = []
    for box, score, mask, prob in zip(boxes, scores, masks, occ):
        score = float(score)
        prob = float(prob)
        if not np.isfinite(score) or score <= 0 or score < confidence:
            continue
        box = np.asarray(box, np.float32) * np.array(
            [w / rw, h / rh, w / rw, h / rh], np.float32
        )
        box[[0, 2]] = box[[0, 2]].clip(0, w)
        box[[1, 3]] = box[[1, 3]].clip(0, h)
        if (
            not np.isfinite(box).all()
            or not np.isfinite(prob)
            or box[2] <= box[0]
            or box[3] <= box[1]
        ):
            continue
        binary = paste_mask(np.asarray(mask).reshape(28, 28), box, (h, w)) > 0.5
        result.append(Instance(score, box, binary, prob, prob >= occlusion_threshold))
    return result


class Detector:
    def __init__(
        self,
        model_path=None,
        conf_threshold=None,
        occlusion_threshold=None,
        backend="onnxruntime",
        device="auto",
    ):
        if model_path is None:
            use_fp16 = backend == "onnxruntime" and device.lower() == "cuda"
            if backend == "onnxruntime" and device.lower() == "auto":
                import onnxruntime as ort

                use_fp16 = "CUDAExecutionProvider" in ort.get_available_providers()
            filename = (
                "melon_convnext_small_fp16_rgb.onnx"
                if backend == "tensorrt"
                else (
                    "melon_convnext_small_fp16.onnx"
                    if use_fp16
                    else "melon_convnext_small.onnx"
                )
            )
            model_path = Path(__file__).with_name(filename)
        self.model_path = Path(model_path)
        if not self.model_path.is_file():
            raise FileNotFoundError(self.model_path)
        config_path = self.model_path.with_name("config.json")
        self.config = (
            json.loads(config_path.read_text()) if config_path.exists() else {}
        )
        self.conf_threshold = float(
            self.config.get("detection_score", 0.9)
            if conf_threshold is None
            else conf_threshold
        )
        self.occlusion_threshold = float(
            self.config.get("occlusion_score", 0.8)
            if occlusion_threshold is None
            else occlusion_threshold
        )
        if not 0 <= self.conf_threshold <= 1 or not 0 <= self.occlusion_threshold <= 1:
            raise ValueError("Thresholds must be in[0,1]")
        self.backend = backend
        if backend in ("onnxruntime", "tensorrt"):
            import onnxruntime as ort

            available = ort.get_available_providers()
            cuda = (
                device.lower() in ("auto", "cuda")
                and "CUDAExecutionProvider" in available
            )
            if device.lower() not in ("auto", "cuda", "cpu"):
                raise ValueError("ONNX Runtime device: auto/cuda/cpu")
            if device.lower() == "cuda" and not cuda:
                raise RuntimeError(
                    "CUDAExecutionProvider unavailable; install onnxruntime-gpu and matching CUDA/cuDNN runtime"
                )
            if backend == "tensorrt" and not cuda:
                raise RuntimeError("TensorRT requires CUDA")
            opts = ort.SessionOptions()
            opts.intra_op_num_threads = 4
            opts.inter_op_num_threads = 1
            if cuda:
                # PyTorch installs NVIDIA shared libraries in this environment; deployment may use system CUDA.
                if hasattr(ort, "preload_dlls"):
                    ort.preload_dlls()
            providers = (
                ["CUDAExecutionProvider", "CPUExecutionProvider"]
                if cuda
                else ["CPUExecutionProvider"]
            )
            if backend == "tensorrt":
                import ctypes
                import tensorrt_libs  # official wheel loads the TensorRT shared libraries

                plugin = (
                    Path(__file__).with_name("tensorrt_plugins")
                    / "libnvinfer_vc_plugin.so.10"
                )
                if not plugin.is_file():
                    raise FileNotFoundError(
                        f"{plugin}: run setup_tensorrt_plugin.py first"
                    )
                ctypes.CDLL(str(plugin), mode=ctypes.RTLD_GLOBAL)
                cache = self.model_path.parent / (
                    "trt_rgb_cache"
                    if self.model_path.stem.endswith("_rgb")
                    else "trt_cache"
                )
                cache.mkdir(exist_ok=True)
                settings = dict(
                    trt_fp16_enable=True,
                    trt_engine_cache_enable=True,
                    trt_engine_cache_path=str(cache),
                    trt_timing_cache_enable=True,
                    trt_timing_cache_path=str(cache),
                    trt_max_workspace_size=2147483648,
                    trt_min_subgraph_size=5,
                    trt_op_types_to_exclude="If,NonMaxSuppression",
                )
                providers = [("TensorrtExecutionProvider", settings)] + providers
            self.session = ort.InferenceSession(
                str(self.model_path), sess_options=opts, providers=providers
            )
            if (
                backend == "tensorrt"
                and "TensorrtExecutionProvider" not in self.session.get_providers()
            ):
                raise RuntimeError(
                    "TensorRT session failed; refusing silent CUDA fallback"
                )
            if backend == "tensorrt":
                self.session.disable_fallback()
            self.rgb_input = [i.name for i in self.session.get_inputs()] == ["rgb"]
            self.pipeline_input = self.rgb_input and len(self.session.get_inputs()[0].shape) == 4
            if cuda and "CUDAExecutionProvider" not in self.session.get_providers():
                raise RuntimeError(
                    "CUDA session creation failed; refusing silent CPU fallback"
                )
            self.device = "CUDA" if cuda else "CPU"
            self.output_names = ["boxes", "scores", "roi_masks", "occlusion_scores"]
        elif backend == "openvino":
            import openvino as ov

            core = ov.Core()
            target = "CPU" if device.lower() == "auto" else device.upper()
            self.session = core.compile_model(
                core.read_model(str(self.model_path)),
                target,
                {"INFERENCE_PRECISION_HINT": "f32"},
            )
            self.device = target
        else:
            raise ValueError("backend must be onnxruntime, tensorrt or openvino")

    def raw(self, tensor, hw):
        inputs = (
            {"rgb": tensor}
            if getattr(self, "rgb_input", False)
            else {"images": tensor, "image_hw": hw}
        )
        if self.backend in ("onnxruntime", "tensorrt"):
            return self.session.run(self.output_names, inputs)
        result = self.session(inputs)
        return [
            np.asarray(result[self.session.output(n)])
            for n in ["boxes", "scores", "roi_masks", "occlusion_scores"]
        ]

    def detect(self, color_img):
        """Input RGB uint8 HWC; return all retained instances in ORIGINAL camera coordinates."""
        if getattr(self, "pipeline_input", False):
            if not isinstance(color_img, np.ndarray) or color_img.dtype != np.uint8 or color_img.shape != (530, 848, 3):
                raise ValueError("Pipeline model requires uint8 RGB shape (530,848,3)")
            names = ["boxes_xyxy", "scores", "classes", "occlusion_probability", "occlusion", "masks"]
            boxes, scores, _classes, probs, occluded, masks = self.session.run(
                names, {"rgb": np.ascontiguousarray(color_img[None])}
            )
            return [
                Instance(float(score), box, mask, float(prob), bool(occ))
                for box, score, mask, prob, occ in zip(boxes, scores, masks, probs, occluded)
                if np.isfinite(score) and score > 0 and score >= self.conf_threshold
            ]
        if getattr(self, "rgb_input", False):
            if (
                not isinstance(color_img, np.ndarray)
                or color_img.dtype != np.uint8
                or color_img.shape != (530, 848, 3)
            ):
                raise ValueError(
                    "GPU preprocessing model requires uint8 RGB shape (530,848,3)"
                )
            tensor = np.ascontiguousarray(color_img)
            hw = np.array([384, 614], np.int64)
        else:
            tensor, hw = prepare_input(color_img)
        return restore_instances(
            self.raw(tensor, hw),
            hw,
            color_img.shape[:2],
            self.conf_threshold,
            self.occlusion_threshold,
        )


def draw_instances(rgb, instances):
    image = cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR)
    for i, obj in enumerate(instances):
        color = (65, 80, 255) if obj.occluded else (70, 220, 80)
        image[obj.mask] = (image[obj.mask] * 0.65 + np.array(color) * 0.35).astype(
            np.uint8
        )
        contours, _ = cv2.findContours(
            obj.mask.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE
        )
        cv2.drawContours(image, contours, -1, color, 2)
        x1, y1, x2, y2 = np.rint(obj.bbox).astype(int)
        cv2.rectangle(image, (x1, y1), (x2, y2), color, 1)
        label = f"ID:{obj.tracker_id if obj.tracker_id is not None else i} score={obj.score:.2f} occ={int(obj.occluded)} p={obj.occlusion_score:.2f}"
        cv2.putText(
            image,
            label,
            (max(x1, 0), max(y1 - 5, 18)),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.5,
            (0, 0, 0),
            3,
            cv2.LINE_AA,
        )
        cv2.putText(
            image,
            label,
            (max(x1, 0), max(y1 - 5, 18)),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.5,
            color,
            1,
            cv2.LINE_AA,
        )
    return image

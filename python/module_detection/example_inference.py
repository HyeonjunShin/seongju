"""Usage: python example_inference.py /path/to/image.png"""
import argparse
from pathlib import Path
import cv2
from src.module_detection.runtime_detector import Detector, draw_instances

if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('image')
    parser.add_argument('--output', default='example_result.jpg')
    args = parser.parse_args()
    bgr = cv2.imread(args.image)
    if bgr is None:
        raise FileNotFoundError(args.image)
    rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
    model = Detector(Path(__file__).with_name('melon_convnext_small_fp16_rgb.onnx'), device='cuda')
    objects = model.detect(rgb)  # uint8 RGB, shape (530,848,3)
    for index, obj in enumerate(objects):
        print(index, 'score=', obj.score, 'bbox=', obj.bbox.tolist(),
              'occluded=', obj.occluded, 'mask_shape=', obj.mask.shape)
    if not cv2.imwrite(args.output, draw_instances(rgb, objects)):
        raise OSError(args.output)

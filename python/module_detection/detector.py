import numpy as np
import cv2
from src.module_detection.runtime_detector import Detector, draw_instances

def main():
    import argparse
    import signal
    import time
    import json
    from pathlib import Path
    parser=argparse.ArgumentParser(description='ConvNeXt instance segmentation + occlusion; original camera coordinates')
    parser.add_argument('--model',default=None)
    parser.add_argument('--backend',choices=('onnxruntime','tensorrt','openvino'),default='onnxruntime')
    parser.add_argument('--device',default=None,help='ONNX Runtime:auto/cuda/cpu; OpenVINO:CPU/GPU/AUTO')
    parser.add_argument('--confidence',type=float,default=None,help='default:validation threshold0.9')
    parser.add_argument('--occlusion-threshold',type=float,default=None,help='default:validation threshold0.8')
    parser.add_argument('--image',help='Run one image without camera shared memory')
    parser.add_argument('--output',default='segmentation_result.jpg')
    parser.add_argument('--shm-module-dir',default='/home/uon/code/melon_segmentation/shared_memory',help='Directory containing system_shm_py CPython extension')
    parser.add_argument('--shm-name',default='system_shm')
    parser.add_argument('--preset',default=None,help='Preset path passed to SystemShm reader')
    parser.add_argument('--wait-ms',type=int,default=30)
    parser.add_argument('--width',type=int,default=848)
    parser.add_argument('--height',type=int,default=530)
    parser.add_argument('--camera-color-order',choices=('rgb','bgr'),default='rgb')
    args=parser.parse_args()
    device=args.device or ('cuda' if args.backend in ('onnxruntime','tensorrt') else 'CPU')
    detector=Detector(args.model,args.confidence,args.occlusion_threshold,args.backend,device)
    if args.image:
        bgr=cv2.imread(args.image)
        if bgr is None:raise FileNotFoundError(args.image)
        rgb=cv2.cvtColor(bgr,cv2.COLOR_BGR2RGB);start=time.perf_counter();objects=detector.detect(rgb);ms=(time.perf_counter()-start)*1000
        output=Path(args.output);output.parent.mkdir(parents=True,exist_ok=True)
        if not cv2.imwrite(str(output),draw_instances(rgb,objects)):raise OSError(output)
        data=[dict(score=o.score,bbox=o.bbox.tolist(),occlusion_score=o.occlusion_score,occluded=o.occluded,mask_area=int(o.mask.sum())) for o in objects]
        output.with_suffix('.json').write_text(json.dumps(dict(instances=data,latency_ms=ms,width=rgb.shape[1],height=rgb.shape[0]),indent=2)+'\n')
        np.savez_compressed(output.with_suffix('.npz'),masks=np.stack([o.mask for o in objects]) if objects else np.empty((0,*rgb.shape[:2]),bool))
        print(f'{len(objects)} instances, {ms:.1f}ms (includes first-run initialization); saved {output}')
        return
    from src.module_detection.system_camera import SystemCamera
    running=True
    def stop(signum,frame):
        nonlocal running
        running=False
    signal.signal(signal.SIGINT,stop);signal.signal(signal.SIGTERM,stop)
    source=SystemCamera(module_dir=args.shm_module_dir,preset=args.preset,shm_name=args.shm_name,timeout_ms=args.wait_ms,width=args.width,height=args.height)
    try:
        window=f'{args.backend} segmentation / occlusion'
        cv2.namedWindow(window,cv2.WINDOW_NORMAL)
        while running:
            frame=source.wait_next()
            if frame is not None:
                color=frame.color
                if args.camera_color_order=='bgr':color=cv2.cvtColor(color,cv2.COLOR_BGR2RGB)
                start=time.perf_counter();objects=detector.detect(color);latency=(time.perf_counter()-start)*1000
                display=draw_instances(color,objects)
                cv2.putText(display,f'Seq:{frame.sequence_id} | {len(objects)} instances | {latency:.1f} ms',(10,25),cv2.FONT_HERSHEY_SIMPLEX,.7,(255,255,255),2,cv2.LINE_AA)
                cv2.imshow(window,display)
            # Process GUI events even when no camera frame arrives.
            if cv2.waitKey(1)&0xff in (ord('q'),27):break
    finally:
        cv2.destroyAllWindows();source.close()


if __name__=='__main__':main()

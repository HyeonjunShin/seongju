"""ByteTrack IDs attached to the original segmentation instances."""
import warnings
import numpy as np
import supervision as sv


class InstanceTracker:
    def __init__(self, activation_threshold=0.8, lost_track_buffer=30):
        # This integration pins supervision 0.30.9, which still provides ByteTrack.
        with warnings.catch_warnings():
            warnings.filterwarnings('ignore', message='The `ByteTrack` was deprecated.*', category=FutureWarning)
            self.tracker = sv.ByteTrack(track_activation_threshold=activation_threshold,
                                        lost_track_buffer=lost_track_buffer, frame_rate=30)

    def update(self, objects):
        detections = sv.Detections(
            xyxy=np.asarray([obj.bbox for obj in objects], dtype=np.float32).reshape(-1, 4),
            confidence=np.asarray([obj.score for obj in objects], dtype=np.float32),
            class_id=np.zeros(len(objects), dtype=int),
            data={'instance_index': np.arange(len(objects))},
        )
        tracked = self.tracker.update_with_detections(detections)
        result = []
        for index, tracker_id in zip(tracked.data.get('instance_index', []), tracked.tracker_id):
            obj = objects[int(index)]
            obj.tracker_id = int(tracker_id)
            result.append(obj)
        return result

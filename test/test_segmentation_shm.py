import uuid
import ctypes
import numpy as np
import system_shm_py


def test_segmentation_roundtrip_and_empty_frame():
    name = 'seg_test_' + uuid.uuid4().hex
    try:
        _roundtrip(name)
    finally:
        ctypes.CDLL(None).shm_unlink(('/' + name).encode())


def _roundtrip(name):
    owner = system_shm_py.SystemShm(name, True, 'test')
    buffer = owner.track()
    masks = np.zeros((2, 530, 848), np.uint8)
    masks[0, 1, 2] = 1
    masks[1, 3, 4] = 1
    buffer.write_segmentation(42, 123, np.array([7, 9]), np.array([.9, .8], np.float32),
                              np.array([[1, 2, 3, 4], [5, 6, 7, 8]], np.float32), masks, np.array([0, 1], np.uint8))
    data = buffer.read_segmentation()
    assert data['sequence_id'] == 42 and data['timestamp_image'] == 123
    np.testing.assert_array_equal(data['tracker_ids'], [7, 9])
    np.testing.assert_allclose(data['scores'], [.9, .8])
    np.testing.assert_array_equal(data['bboxes'], [[1, 2, 3, 4], [5, 6, 7, 8]])
    np.testing.assert_array_equal(data['masks'], masks)
    np.testing.assert_array_equal(data['occluded'], [0, 1])
    buffer.write_segmentation(43, 124, np.array([], np.int64), np.array([], np.float32),
                              np.empty((0, 4), np.float32), np.empty((0, 530, 848), np.uint8), np.empty(0, np.uint8))
    assert buffer.read_segmentation()['masks'].shape == (0, 530, 848)


def test_segmentation_capacity_100():
    name = 'seg_capacity_' + uuid.uuid4().hex
    try:
        owner = system_shm_py.SystemShm(name, True, 'test')
        buffer = owner.track()
        masks = np.zeros((101, 530, 848), np.uint8)
        masks[99, 10, 20] = 1
        ids = np.arange(101, dtype=np.int64)
        scores = np.linspace(.1, .9, 101, dtype=np.float32)
        boxes = np.zeros((101, 4), np.float32)
        occluded = np.zeros(101, np.uint8)
        buffer.write_segmentation(42, 123, ids[:100], scores[:100], boxes[:100], masks[:100], occluded[:100])
        result = buffer.read_segmentation()
        assert len(result['tracker_ids']) == 100
        assert result['tracker_ids'][-1] == 99 and result['masks'][99, 10, 20] == 1
        try:
            buffer.write_segmentation(43, 124, ids, scores, boxes, masks, occluded)
        except ValueError as error:
            assert 'too many objects' in str(error)
        else:
            raise AssertionError('101 objects must exceed the buffer limit')
        assert buffer.read_segmentation()['sequence_id'] == 42
    finally:
        ctypes.CDLL(None).shm_unlink(('/' + name).encode())

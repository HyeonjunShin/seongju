from system_shm_py import SystemShm

shm = SystemShm(
    shm_name="system_shm",
    is_owner=False,  # 기존 메모리에 접속
    client_name="StateProducer",
    timeout_ms=5000,
)


track = shm.track()
print(track.read().pose)
print(track.read().sequence_id)
print(track.read().timestamp_detected)
print(track.read().tracker_id)
print(track.read().timestamp_image)

import { MathUtils, Matrix4 } from 'three';

// Fixed X → Y → Z: R = Rz(yaw) Ry(pitch) Rx(roll), as in visualization.py.
export function updateFrame(axes, values) {
  const { x, y, z, roll, pitch, yaw, size } = values;
  if (![x, y, z, roll, pitch, yaw, size].every(Number.isFinite) || size <= 0) {
    throw Error('위치와 회전은 유한한 수, 축 길이는 양수여야 합니다.');
  }
  axes.position.set(x, y, z);
  axes.rotation.set(...[roll, pitch, yaw].map(MathUtils.degToRad), 'ZYX');
  axes.scale.setScalar(size);
}

export function frameTransforms(axes) {
  // AxesHelper.scale is a visual length, not part of the rigid calibration pose.
  const forward = new Matrix4().makeRotationFromQuaternion(axes.quaternion);
  forward.setPosition(axes.position);
  return { forward, inverse: forward.clone().invert() };
}

export function formatMatrix(matrix) {
  const rows = Array.from({ length: 4 }, (_, row) =>
    Array.from({ length: 4 }, (_, col) => Number(matrix.elements[col * 4 + row].toPrecision(12)))
  );
  return '[\n' + rows.map(row => '  ' + JSON.stringify(row)).join(',\n') + '\n]';
}

import { MathUtils, Matrix4 } from 'three';

const numericKeys = ['x', 'y', 'z', 'roll', 'pitch', 'yaw', 'size'];

function validateNumbers(values) {
  if (!numericKeys.every(key => Number.isFinite(values[key])) || values.size <= 0) {
    throw Error('위치와 회전은 유한한 수, 축 길이는 양수여야 합니다.');
  }
}

export function parseFrameFile(text) {
  const data = JSON.parse(text);
  if (!data || data.version !== 1 || !Array.isArray(data.frames)) {
    throw Error('지원하지 않는 좌표계 파일 형식입니다.');
  }
  return data.frames.map(frame => {
    if (!frame || typeof frame.name !== 'string' || !frame.name.trim() ||
        frame.name.length > 60 || typeof frame.visible !== 'boolean') {
      throw Error('좌표계 이름 또는 표시 여부가 올바르지 않습니다.');
    }
    validateNumbers(frame);
    return Object.fromEntries(['name', ...numericKeys, 'visible'].map(key => [key, frame[key]]));
  });
}

// Fixed X → Y → Z: R = Rz(yaw) Ry(pitch) Rx(roll), as in visualization.py.
export function updateFrame(axes, values) {
  const { x, y, z, roll, pitch, yaw, size } = values;
  validateNumbers(values);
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

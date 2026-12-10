import { STLLoader } from './vendor/STLLoader.js';

export function parseSTL(buffer) {
  const geometry = new STLLoader().parse(buffer);
  try {
    const positions = geometry.getAttribute('position');
    if (!positions || !positions.count || positions.count % 3) throw Error('삼각형 데이터가 없습니다.');
    for (const value of positions.array) {
      if (!Number.isFinite(value)) throw Error('유효하지 않은 좌표가 있습니다.');
    }
    geometry.computeBoundingBox();
    if (geometry.boundingBox.min.distanceTo(geometry.boundingBox.max) === 0) {
      throw Error('모델의 크기가 0입니다.');
    }
    geometry.computeVertexNormals();
    return geometry;
  } catch (error) {
    geometry.dispose();
    throw error;
  }
}

import * as THREE from 'three';
import { OrbitControls } from './vendor/OrbitControls.js';
import { parseSTL } from './model.js';
import { updateFrame, frameTransforms, formatMatrix } from './frames.js?v=20261210-matrix-1';

const $ = id => document.getElementById(id);
const viewport = $('viewport');
const scene = new THREE.Scene();
const camera = new THREE.PerspectiveCamera(45, 1, 0.01, 1000);
camera.up.set(0, 0, 1);
camera.position.set(3, -4, 3);
const renderer = new THREE.WebGLRenderer({ antialias: true, alpha: true });
renderer.setPixelRatio(Math.min(devicePixelRatio, 2));
renderer.domElement.setAttribute('aria-label', 'STL 모델: 마우스로 회전, 휠로 확대, 우클릭으로 이동');
viewport.prepend(renderer.domElement);
const controls = new OrbitControls(camera, renderer.domElement);
controls.enableDamping = true;
scene.add(new THREE.HemisphereLight(0xddeeff, 0x334055, 2.5));
const light = new THREE.DirectionalLight(0xffffff, 3);
light.position.set(2, -3, 5);
scene.add(light);
const material = new THREE.MeshStandardMaterial({ color: $('color').value, roughness: 0.5, metalness: 0.12, side: THREE.DoubleSide });
let mesh, grid, axes, radius = 1, center = new THREE.Vector3(), loadId = 0;
const frames = [];
let editingFrame = null, frameNumber = 1;
let matrixFrame = null;
const frameForm = $('frame-form');

function fit() {
  if (!mesh) return;
  const bounds = mesh.geometry.boundingBox.clone();
  for (const frame of frames) {
    if (!frame.axes.visible) continue;
    frame.axes.updateMatrixWorld(true);
    for (const point of [[0, 0, 0], [1, 0, 0], [0, 1, 0], [0, 0, 1]]) {
      bounds.expandByPoint(new THREE.Vector3(...point).applyMatrix4(frame.axes.matrixWorld));
    }
  }
  const viewCenter = bounds.getCenter(new THREE.Vector3());
  const viewRadius = bounds.getSize(new THREE.Vector3()).length() / 2;
  const halfFov = THREE.MathUtils.degToRad(camera.fov / 2);
  const limitingFov = Math.min(halfFov, Math.atan(Math.tan(halfFov) * camera.aspect));
  const distance = viewRadius / Math.sin(limitingFov) * 1.2;
  controls.target.copy(viewCenter);
  camera.position.copy(viewCenter).add(new THREE.Vector3(1, -1.5, 1).normalize().multiplyScalar(distance));
  camera.near = Math.max(viewRadius / 10000, 1e-10);
  camera.far = Math.max(distance * 20, viewRadius * 100);
  controls.minDistance = viewRadius * 0.02;
  controls.maxDistance = distance * 10;
  camera.updateProjectionMatrix();
  controls.update();
}

new ResizeObserver(() => {
  const { width, height } = viewport.getBoundingClientRect();
  renderer.setSize(width, height);
  camera.aspect = width / height;
  camera.updateProjectionMatrix();
}).observe(viewport);

async function openFile(file) {
  if (!file) return;
  const id = ++loadId;
  $('message').textContent = '';
  if (!/\.stl$/i.test(file.name) || file.size > 100 * 1024 * 1024) {
    $('state').textContent = mesh ? '모델 표시 중' : '준비됨';
    $('message').textContent = '100 MB 이하의 .stl 파일을 선택해 주세요.';
    return;
  }
  $('state').textContent = '불러오는 중…';
  let geometry;
  try {
    const buffer = await file.arrayBuffer();
    if (id !== loadId) return;
    geometry = parseSTL(buffer);
    const size = geometry.boundingBox.getSize(new THREE.Vector3());
    center = geometry.boundingBox.getCenter(new THREE.Vector3());
    radius = size.length() / 2;
    if (mesh) { scene.remove(mesh); mesh.geometry.dispose(); }
    for (const helper of [grid, axes]) {
      if (helper) { scene.remove(helper); helper.geometry.dispose(); helper.material.dispose(); }
    }
    if (!mesh) {
      frameForm.elements.namedItem('size').value = Number((radius * 0.4).toPrecision(5));
      $('frame-message').textContent = '';
    }
    mesh = new THREE.Mesh(geometry, material);
    scene.add(mesh);
    grid = new THREE.GridHelper(radius * 3, 20, 0x4a627d, 0x26384d);
    grid.rotation.x = Math.PI / 2;
    grid.position.set(center.x, center.y, geometry.boundingBox.min.z - radius * 0.005);
    grid.visible = $('grid').checked;
    axes = new THREE.AxesHelper(radius * 0.7);
    axes.visible = $('axes').checked;
    scene.add(grid, axes);
    $('filename').textContent = file.name;
    $('filesize').textContent = `${(file.size / 1024 / 1024).toLocaleString('ko-KR', { maximumFractionDigits: 2 })} MB`;
    $('triangles').textContent = (geometry.attributes.position.count / 3).toLocaleString('ko-KR');
    $('dimensions').textContent = size.toArray().map(n => Number(n.toPrecision(6)).toString()).join(' × ');
    $('empty').hidden = true;
    $('fit').disabled = false;
    $('frame-fields').disabled = false;
    $('state').textContent = '모델 표시 중';
    fit();
  } catch (error) {
    if (id !== loadId) return;
    $('state').textContent = mesh ? '모델 표시 중' : '준비됨';
    $('message').textContent = '파일을 열 수 없습니다. 올바른 STL 파일인지 확인해 주세요.';
    console.error(error);
  }
}

function resetFrameForm() {
  editingFrame = null;
  frameForm.reset();
  frameForm.elements.namedItem('name').value = `Frame ${frameNumber}`;
  frameForm.elements.namedItem('size').value = Number((radius * 0.4).toPrecision(5));
  $('frame-save').textContent = '좌표계 추가';
  $('frame-cancel').hidden = true;
  $('frame-message').textContent = '';
}

function renderMatrices() {
  if (!frames.includes(matrixFrame)) matrixFrame = frames[0] ?? null;
  $('matrix-panel').hidden = !matrixFrame;
  $('matrix-message').textContent = '';
  $('matrix-frame').replaceChildren();
  frames.forEach((frame, index) => {
    const option = document.createElement('option');
    option.value = index;
    option.textContent = frame.values.name;
    option.selected = frame === matrixFrame;
    $('matrix-frame').append(option);
  });
  if (!matrixFrame) {
    $('matrix-forward').value = '';
    $('matrix-inverse').value = '';
    $('matrix-title').textContent = '변환 행렬';
    return;
  }
  const { forward, inverse } = frameTransforms(matrixFrame.axes);
  $('matrix-title').textContent = `변환 행렬 · ${matrixFrame.values.name}`;
  $('matrix-forward').value = formatMatrix(forward);
  $('matrix-inverse').value = formatMatrix(inverse);
}

$('matrix-frame').addEventListener('change', event => {
  matrixFrame = frames[Number(event.target.value)];
  renderMatrices();
});
for (const button of document.querySelectorAll('[data-copy]')) {
  button.addEventListener('click', async () => {
    const text = $(button.dataset.copy);
    try {
      await navigator.clipboard.writeText(text.value);
      $('matrix-message').textContent = '행렬을 복사했습니다.';
    } catch {
      text.focus();
      text.select();
      $('matrix-message').textContent = '자동 복사가 불가능합니다. 선택된 행렬을 Ctrl+C (Mac: ⌘C)로 복사해 주세요.';
    }
  });
}

function renderFrameList() {
  $('frame-list').replaceChildren();
  for (const frame of frames) {
    const row = document.createElement('div');
    row.className = 'frame-item';
    const label = document.createElement('label');
    const visible = document.createElement('input');
    visible.type = 'checkbox';
    visible.checked = frame.axes.visible;
    visible.addEventListener('change', () => {
      frame.axes.visible = visible.checked;
      frame.label.hidden = !visible.checked;
    });
    const name = document.createElement('span');
    name.textContent = frame.values.name;
    label.append(visible, name);
    row.append(label);
    for (const action of ['edit', 'delete']) {
      const button = document.createElement('button');
      button.type = 'button';
      button.dataset.action = action;
      button.textContent = action === 'edit' ? '수정' : '삭제';
      button.setAttribute('aria-label', `${frame.values.name} ${button.textContent}`);
      button.addEventListener('click', () => {
        if (action === 'edit') {
          matrixFrame = frame;
          renderMatrices();
          editingFrame = frame;
          for (const [key, value] of Object.entries(frame.values)) frameForm.elements.namedItem(key).value = value;
          $('frame-save').textContent = '변경 저장';
          $('frame-cancel').hidden = false;
          $('frame-message').textContent = '';
          frameForm.elements.namedItem('name').focus();
        } else {
          scene.remove(frame.axes);
          frame.axes.geometry.dispose();
          frame.axes.material.dispose();
          frame.label.remove();
          frames.splice(frames.indexOf(frame), 1);
          if (editingFrame === frame) resetFrameForm();
          renderFrameList();
        }
      });
      row.append(button);
    }
    $('frame-list').append(row);
  }
  renderMatrices();
}

frameForm.addEventListener('submit', event => {
  event.preventDefault();
  if (!mesh) return;
  const values = Object.fromEntries(new FormData(frameForm));
  values.name = values.name.trim();
  for (const key of ['x', 'y', 'z', 'roll', 'pitch', 'yaw', 'size']) values[key] = Number(values[key]);
  if (!values.name) {
    $('frame-message').textContent = '좌표계 이름을 입력해 주세요.';
    return;
  }
  const helper = editingFrame?.axes ?? new THREE.AxesHelper(1);
  try {
    updateFrame(helper, values);
  } catch (error) {
    if (!editingFrame) { helper.geometry.dispose(); helper.material.dispose(); }
    $('frame-message').textContent = error.message;
    return;
  }
  if (editingFrame) {
    matrixFrame = editingFrame;
    editingFrame.values = values;
    editingFrame.label.textContent = values.name;
  } else {
    const label = document.createElement('span');
    label.className = 'frame-label';
    label.textContent = values.name;
    viewport.append(label);
    matrixFrame = { axes: helper, label, values };
    frames.push(matrixFrame);
    scene.add(helper);
    frameNumber++;
  }
  resetFrameForm();
  renderFrameList();
  fit();
});
$('frame-cancel').addEventListener('click', resetFrameForm);

$('file').addEventListener('change', event => {
  openFile(event.target.files[0]);
  event.target.value = '';
});
$('fit').addEventListener('click', fit);
$('wireframe').addEventListener('change', event => { material.wireframe = event.target.checked; });
$('color').addEventListener('input', event => material.color.set(event.target.value));
$('grid').addEventListener('change', event => { if (grid) grid.visible = event.target.checked; });
$('axes').addEventListener('change', event => { if (axes) axes.visible = event.target.checked; });
let dragDepth = 0;
window.addEventListener('dragenter', event => {
  event.preventDefault();
  if (Array.from(event.dataTransfer.types).includes('Files')) { dragDepth++; viewport.classList.add('dragging'); }
});
window.addEventListener('dragover', event => event.preventDefault());
window.addEventListener('dragleave', () => {
  if (--dragDepth <= 0) { dragDepth = 0; viewport.classList.remove('dragging'); }
});
window.addEventListener('drop', event => {
  event.preventDefault();
  dragDepth = 0;
  viewport.classList.remove('dragging');
  openFile(event.dataTransfer.files[0]);
});
renderer.domElement.addEventListener('webglcontextlost', event => {
  event.preventDefault();
  $('message').textContent = '그래픽 연결이 끊겼습니다. 페이지를 새로고침하고 파일을 다시 열어 주세요.';
});
const labelPosition = new THREE.Vector3();
renderer.setAnimationLoop(() => {
  controls.update();
  renderer.render(scene, camera);
  for (const frame of frames) {
    labelPosition.copy(frame.axes.position).project(camera);
    frame.label.hidden = !frame.axes.visible || Math.abs(labelPosition.z) > 1 || Math.abs(labelPosition.x) > 1 || Math.abs(labelPosition.y) > 1;
    frame.label.style.left = `${(labelPosition.x + 1) * viewport.clientWidth / 2}px`;
    frame.label.style.top = `${(1 - labelPosition.y) * viewport.clientHeight / 2}px`;
  }
});

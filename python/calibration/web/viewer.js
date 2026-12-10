import * as THREE from 'three';
import { OrbitControls } from './vendor/OrbitControls.js';
import { parseSTL } from './model.js';
import { updateFrame, frameTransforms, formatMatrix, parseFrameFile } from './frames.js?v=20261210-files-1';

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
let currentFile = null, dirty = false, formDirty = false, editRevision = 0;
let folderFiles = [];
const fileLocations = new Map();
const inferredLocations = new WeakMap();
let saving = false;
const filePath = file => fileLocations.get(file)?.path || inferredLocations.get(file)?.path || file.webkitRelativePath || file.name;
const sidecarPath = file => filePath(file).replace(/\.stl$/i, '.frames.json');
const folderAccessHelp = '폴더 선택이 취소되었거나 접근 권한이 승인되지 않았습니다. 폴더를 선택했는데도 이 메시지가 나오면 VS Code 밖의 Chrome/Edge에서 같은 주소를 열어 주세요.';

function updateSaveStatus() {
  $('frames-export').disabled = !mesh || saving;
  $('frames-import').disabled = !mesh || saving;
  $('frames-status').textContent = dirty || formDirty ? '저장하지 않은 변경 있음' : '';
}

function markDirty() {
  editRevision++;
  dirty = true;
  updateSaveStatus();
}

function restoreModelSelection() {
  const select = $('folder-model');
  const path = currentFile ? filePath(currentFile) : '';
  select.value = Array.from(select.options).some(option => option.value === path) ? path : '';
}

function addFrame(values, visible = true, helper = new THREE.AxesHelper(1)) {
  updateFrame(helper, values);
  helper.visible = visible;
  const label = document.createElement('span');
  label.className = 'frame-label';
  label.textContent = values.name;
  label.hidden = !visible;
  viewport.append(label);
  const frame = { axes: helper, label, values };
  frames.push(frame);
  scene.add(helper);
  return frame;
}

function removeFrame(frame) {
  scene.remove(frame.axes);
  frame.axes.geometry.dispose();
  frame.axes.material.dispose();
  frame.label.remove();
  frames.splice(frames.indexOf(frame), 1);
}

function replaceFrames(savedFrames) {
  for (const frame of [...frames]) removeFrame(frame);
  matrixFrame = null;
  frameNumber = savedFrames.length + 1;
  for (const { visible, ...values } of savedFrames) addFrame(values, visible);
}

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

function savingBlocksModelChange() {
  if (!saving) return false;
  $('message').textContent = '저장 중입니다. 저장이 끝난 뒤 모델을 열어 주세요.';
  $('state').textContent = mesh ? '모델 표시 중' : '준비됨';
  restoreModelSelection();
  return true;
}

async function sameFileContents(first, second) {
  if (first.size !== second.size) return false;
  const chunkSize = 1024 * 1024;
  for (let offset = 0; offset < first.size; offset += chunkSize) {
    const buffers = await Promise.all([first, second].map(file => file.slice(offset, offset + chunkSize).arrayBuffer()));
    const left = new Uint8Array(buffers[0]), right = new Uint8Array(buffers[1]);
    if (!left.every((byte, index) => byte === right[index])) return false;
  }
  return true;
}

async function resolveFileLocation(file) {
  if (fileLocations.has(file)) return fileLocations.get(file);
  if (file.webkitRelativePath) return null;
  let match = null;
  for (const [knownFile, location] of fileLocations) {
    if (knownFile.name !== file.name || knownFile.size !== file.size || !location.directory) continue;
    let sameContents;
    try { sameContents = await sameFileContents(file, knownFile); }
    catch { continue; } // A previously selected File may be stale after a disk change.
    if (!sameContents) continue;
    if (match && match.directory !== location.directory) {
      if (!match.directory.isSameEntry || !await match.directory.isSameEntry(location.directory)) return null;
    }
    match = location;
  }
  if (!match || !window.confirm(`이전에 연 ${match.path}와 이름·내용이 같습니다. 해당 폴더의 좌표계를 불러올까요?`)) return null;
  inferredLocations.set(file, match);
  return match;
}

async function openFile(file, companion = null) {
  if (!file || savingBlocksModelChange()) return;
  const id = ++loadId;
  const revision = editRevision;
  if ((dirty || formDirty) && !window.confirm('저장하지 않은 좌표계 변경이 있습니다. 변경 내용을 버리고 다른 모델을 열까요?')) {
    $('state').textContent = mesh ? '모델 표시 중' : '준비됨';
    restoreModelSelection();
    return;
  }
  $('message').textContent = '';
  if (!/\.stl$/i.test(file.name) || file.size > 100 * 1024 * 1024) {
    $('state').textContent = mesh ? '모델 표시 중' : '준비됨';
    $('message').textContent = '100 MB 이하의 .stl 파일을 선택해 주세요.';
    restoreModelSelection();
    return;
  }
  $('state').textContent = '불러오는 중…';
  let geometry;
  let failure = '파일을 열 수 없습니다. 올바른 STL 파일인지 확인해 주세요.';
  try {
    const buffer = await file.arrayBuffer();
    if (id !== loadId) return;
    geometry = parseSTL(buffer);
    let savedFrames = [];
    const directory = (companion ? fileLocations.get(file) : await resolveFileLocation(file))?.directory;
    if (directory && !companion) {
      failure = '좌표계 파일을 읽을 수 없습니다. 폴더 접근 권한을 확인해 주세요.';
      try {
        const handle = await directory.getFileHandle(file.name.replace(/\.stl$/i, '.frames.json'));
        companion = await handle.getFile();
      } catch (error) {
        if (error.name !== 'NotFoundError') throw error;
        companion = null;
      }
    }
    if (companion) {
      failure = '좌표계 파일을 읽을 수 없습니다. JSON 형식과 입력값을 확인해 주세요.';
      if (companion.size > 5 * 1024 * 1024) throw Error('좌표계 파일은 5 MB 이하여야 합니다.');
      savedFrames = parseFrameFile(await companion.text());
    }
    if (id !== loadId || savingBlocksModelChange()) { geometry.dispose(); return; }
    if (revision !== editRevision && (dirty || formDirty) &&
        !window.confirm('모델을 불러오는 동안 좌표계가 변경되었습니다. 변경 내용을 버리고 다른 모델을 열까요?')) {
      geometry.dispose();
      $('state').textContent = mesh ? '모델 표시 중' : '준비됨';
      restoreModelSelection();
      return;
    }
    const size = geometry.boundingBox.getSize(new THREE.Vector3());
    center = geometry.boundingBox.getCenter(new THREE.Vector3());
    radius = size.length() / 2;
    if (mesh) { scene.remove(mesh); mesh.geometry.dispose(); }
    for (const helper of [grid, axes]) {
      if (helper) { scene.remove(helper); helper.geometry.dispose(); helper.material.dispose(); }
    }
    replaceFrames(savedFrames);
    resetFrameForm();
    dirty = false;
    currentFile = file;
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
    renderFrameList();
    updateSaveStatus();
    $('frames-status').textContent = companion
      ? `${companion.name} · 좌표계 ${savedFrames.length}개 불러옴`
      : directory || file.webkitRelativePath
        ? `${file.name.replace(/\.stl$/i, '.frames.json')} 없음`
        : '좌표계 자동 복원: 폴더 열기 또는 STL과 JSON을 함께 선택하세요.';
    restoreModelSelection();
    fit();
  } catch (error) {
    geometry?.dispose();
    if (id !== loadId) return;
    $('state').textContent = mesh ? '모델 표시 중' : '준비됨';
    $('message').textContent = failure;
    restoreModelSelection();
    console.error(error);
  }
}

function resetFrameForm() {
  formDirty = false;
  editingFrame = null;
  frameForm.reset();
  frameForm.elements.namedItem('name').value = `Frame ${frameNumber}`;
  frameForm.elements.namedItem('size').value = Number((radius * 0.4).toPrecision(5));
  $('frame-save').textContent = '좌표계 추가';
  $('frame-cancel').hidden = true;
  $('frame-message').textContent = '';
  updateSaveStatus();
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
      markDirty();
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
          formDirty = false;
          updateSaveStatus();
          for (const [key, value] of Object.entries(frame.values)) frameForm.elements.namedItem(key).value = value;
          $('frame-save').textContent = '변경 저장';
          $('frame-cancel').hidden = false;
          $('frame-message').textContent = '';
          frameForm.elements.namedItem('name').focus();
        } else {
          removeFrame(frame);
          markDirty();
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
    matrixFrame = addFrame(values, true, helper);
    frameNumber++;
  }
  resetFrameForm();
  markDirty();
  renderFrameList();
});
$('frame-cancel').addEventListener('click', resetFrameForm);

function openModel(file) {
  const companion = fileLocations.has(file) ? null
    : folderFiles.find(candidate => filePath(candidate) === sidecarPath(file));
  return openFile(file, companion);
}

function setFolderFiles(files) {
  ++loadId;
  $('state').textContent = mesh ? '모델 표시 중' : '준비됨';
  folderFiles = files;
  const models = folderFiles.filter(file => /\.stl$/i.test(file.name))
    .sort((a, b) => filePath(a).localeCompare(filePath(b)));
  const select = $('folder-model');
  select.replaceChildren(new Option('모델을 선택하세요', ''));
  for (const file of models) select.add(new Option(filePath(file), filePath(file)));
  $('folder-models').hidden = !models.length;
  restoreModelSelection();
  if (models.length === 1) openModel(models[0]);
  if (!models.length) $('message').textContent = '선택한 폴더에 STL 파일이 없습니다.';
}

async function readDirectory(directory, path = directory.name) {
  const files = [];
  for await (const handle of directory.values()) {
    const entryPath = `${path}/${handle.name}`;
    if (handle.kind === 'directory') files.push(...await readDirectory(handle, entryPath));
    else if (/\.stl$|\.frames\.json$/i.test(handle.name)) {
      const file = await handle.getFile();
      fileLocations.set(file, { directory, path: entryPath });
      files.push(file);
    }
  }
  return files;
}

$('folder-open').addEventListener('click', async () => {
  if (!window.showDirectoryPicker) { $('folder').click(); return; }
  try {
    const directory = await window.showDirectoryPicker({ id: 'stl-models', mode: 'readwrite' });
    const id = ++loadId;
    const files = await readDirectory(directory);
    if (id === loadId) setFolderFiles(files);
  } catch (error) {
    $('message').textContent = error.name === 'AbortError' ? folderAccessHelp : `폴더를 열 수 없습니다: ${error.message}`;
    console.error('폴더 열기 실패', error);
  }
});
$('folder').addEventListener('change', event => {
  const files = Array.from(event.target.files);
  event.target.value = '';
  setFolderFiles(files);
});
$('folder-model').addEventListener('change', event => {
  const file = folderFiles.find(file => filePath(file) === event.target.value);
  if (file) openModel(file);
  else restoreModelSelection();
});
async function importFrameFile(file) {
  if (!file) return;
  if (!currentFile) { $('message').textContent = 'STL 파일을 먼저 열어 주세요.'; return; }
  if (savingBlocksModelChange()) return;
  const target = currentFile;
  const id = ++loadId;
  const revision = editRevision;
  $('state').textContent = '모델 표시 중';
  if ((dirty || formDirty) && !window.confirm('현재 좌표계를 JSON 파일의 내용으로 교체할까요? 저장하지 않은 변경은 사라집니다.')) return;
  try {
    if (file.size > 5 * 1024 * 1024) throw Error('좌표계 파일은 5 MB 이하여야 합니다.');
    const text = await file.text();
    const data = JSON.parse(text);
    if (data?.model && data.model !== target.name) throw Error(`다른 모델의 좌표계입니다: ${data.model}`);
    const savedFrames = parseFrameFile(text);
    if (id !== loadId || currentFile !== target || savingBlocksModelChange()) return;
    if (revision !== editRevision && (dirty || formDirty) &&
        !window.confirm('JSON을 읽는 동안 좌표계가 변경되었습니다. JSON 내용으로 교체할까요?')) return;
    replaceFrames(savedFrames);
    resetFrameForm();
    dirty = false;
    renderFrameList();
    updateSaveStatus();
    $('message').textContent = '';
    $('frames-status').textContent = `${file.name} · 좌표계 ${savedFrames.length}개 불러옴`;
  } catch (error) {
    if (id !== loadId || currentFile !== target) return;
    $('frames-status').textContent = `좌표계 불러오기 실패: ${error.message}`;
    console.error('좌표계 불러오기 실패', error);
  }
}

$('frames-import').addEventListener('click', () => $('frames-file').click());
$('frames-file').addEventListener('change', event => {
  importFrameFile(event.target.files[0]);
  event.target.value = '';
});

function openSelectedFiles(files) {
  const selected = Array.from(files);
  const file = selected.find(candidate => /\.stl$/i.test(candidate.name));
  if (!file) {
    const json = selected.find(candidate => /\.json$/i.test(candidate.name));
    if (json) return importFrameFile(json);
    $('message').textContent = 'STL 또는 좌표계 JSON 파일을 선택해 주세요.';
    return;
  }
  const companion = selected.find(candidate => candidate.name === file.name.replace(/\.stl$/i, '.frames.json'));
  return openFile(file, companion);
}

$('file').addEventListener('change', event => {
  openSelectedFiles(event.target.files);
  event.target.value = '';
});
frameForm.addEventListener('input', () => {
  editRevision++;
  formDirty = true;
  updateSaveStatus();
  $('frame-cancel').hidden = false;
});
$('frames-export').addEventListener('click', async () => {
  if (!currentFile || saving) return;
  if (formDirty) {
    $('frame-message').textContent = '입력 내용을 먼저 추가·변경 저장하거나 취소해 주세요.';
    return;
  }
  const file = currentFile;
  const revision = editRevision;
  const name = file.name.replace(/\.stl$/i, '.frames.json');
  const data = JSON.stringify({ version: 1, model: file.name,
    frames: frames.map(frame => ({ ...frame.values, visible: frame.axes.visible })) }, null, 2) + '\n';
  saving = true;
  updateSaveStatus();
  let writable;
  let stage = '폴더 선택';
  try {
    let directory = fileLocations.get(file)?.directory;
    if (!directory) {
      if (!window.showDirectoryPicker) throw Error('직접 저장을 지원하는 Chrome 또는 Edge에서 폴더 열기를 사용해 주세요.');
      directory = await window.showDirectoryPicker({ id: 'stl-models', mode: 'readwrite' });
      stage = 'STL 확인';
      try {
        const modelHandle = await directory.getFileHandle(file.name);
        if (!await sameFileContents(file, await modelHandle.getFile())) {
          throw Error('같은 이름의 다른 STL 파일입니다. 원본 STL이 있는 폴더를 선택해 주세요.');
        }
      }
      catch (error) {
        if (error.name === 'NotFoundError') throw Error(`${file.name}이 있는 폴더를 선택해 주세요.`);
        throw error;
      }
      fileLocations.set(file, { directory, path: filePath(file) });
    }
    stage = '저장 파일 열기';
    const handle = await directory.getFileHandle(name, { create: true });
    writable = await handle.createWritable();
    stage = '파일 쓰기';
    await writable.write(data);
    stage = '저장 확정';
    await writable.close();
    writable = null;
    if (currentFile === file) {
      if (editRevision === revision && !formDirty) dirty = false;
      updateSaveStatus();
      $('frames-status').textContent = `${directory.name}/${name} 저장 완료${dirty || formDirty ? ' · 이후 변경은 미저장' : ''}`;
    }
  } catch (error) {
    if (writable) { try { await writable.abort(); } catch {} }
    console.error('좌표계 저장 실패', stage, error);
    if (currentFile === file) {
      $('frames-status').textContent = stage === '폴더 선택' && error.name === 'AbortError'
        ? `저장되지 않았습니다. ${folderAccessHelp}`
        : `저장 실패 (${stage}): ${error.message} [${error.name}]`;
    }
  } finally {
    saving = false;
    $('frames-export').disabled = !mesh;
    $('frames-import').disabled = !mesh;
  }
});
window.addEventListener('beforeunload', event => {
  if (dirty || formDirty) { event.preventDefault(); event.returnValue = ''; }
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
  openSelectedFiles(event.dataTransfer.files);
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

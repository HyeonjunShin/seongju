"""Local robot monitor with an embedded mapping viewer."""

import argparse
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import json
from pathlib import Path
import sys
import time
from urllib.parse import urlsplit

import cv2
import numpy as np
import system_shm_py

sys.path.insert(0, str(Path(__file__).resolve().parent))
from mapping_viewer_backend import MappingViewerBackend
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "python/module_detection"))


def encode_frame(frame, kind):
    if kind == "color":
        image = cv2.cvtColor(frame.color, cv2.COLOR_RGB2BGR)
    elif kind == "depth":
        depth = frame.depth
        image = cv2.applyColorMap(
            (np.clip(depth, 0, 2000) * (255 / 2000)).astype(np.uint8), cv2.COLORMAP_JET
        )
        image[depth == 0] = 0
    else:
        raise ValueError("unknown stream")
    ok, data = cv2.imencode(".jpg", image, [cv2.IMWRITE_JPEG_QUALITY, 75])
    if not ok:
        raise ValueError("JPEG encoding failed")
    return data.tobytes()


def segmentation_image(seg):
    if not seg["sequence_id"]:
        return None
    image = np.zeros((530, 848, 3), dtype=np.uint8)
    palette = [(80, 210, 255), (120, 230, 100), (240, 140, 220), (240, 180, 80)]
    for tracker_id, score, bbox, mask in zip(
        seg["tracker_ids"], seg["scores"], seg["bboxes"], seg["masks"]
    ):
        color = palette[int(tracker_id) % len(palette)]
        image[mask != 0] = color
        x1, y1, x2, y2 = np.rint(bbox).astype(int)
        cv2.rectangle(image, (x1, y1), (x2, y2), color, 2)
        cv2.putText(image, f"ID {tracker_id}  {score:.2f}",
                    (x1, max(15, y1 - 5)), cv2.FONT_HERSHEY_SIMPLEX, 0.5, color, 1)
    cv2.putText(image, f"Frame {seg['sequence_id']}  depth time {seg['timestamp_image']} us",
                (10, 520), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1)
    return image


def snapshot(camera, robot, state, track):
    frame, pose, obj = camera.read(), robot.read(), track.read()
    now = time.time_ns() // 1000
    result = {
        "now_us": now,
        "state": state.read(),
        "robot": None,
        "object": {
            "sequence_id": obj.sequence_id,
            "timestamp_image": obj.timestamp_image,
            "timestamp_detected": obj.timestamp_detected,
            "tracker_id": obj.tracker_id,
            "valid": obj.valid,
            "pose": obj.pose.tolist(),
        },
        "camera": None,
    }
    if pose is not None:
        result["robot"] = {
            "sequence_id": pose.sequence_id,
            "timestamp_us": pose.timestamp_us,
            "source_timestamp_ns": str(pose.source_timestamp_ns),
            "position_mm": [pose.pose.x, pose.pose.y, pose.pose.z],
            "rpy_deg": [pose.pose.a, pose.pose.b, pose.pose.c],
            "joints_deg": [getattr(pose.joint, f"angle_{i}") for i in range(1, 7)],
        }
    if frame.sequence_id:
        depth = frame.depth
        result["camera"] = {
            "sequence_id": frame.sequence_id,
            "timestamp_color": frame.timestamp_color,
            "timestamp_depth": frame.timestamp_depth,
            "center_depth_mm": int(depth[depth.shape[0] // 2, depth.shape[1] // 2]),
        }
    return result


HTML = r"""<!doctype html>
<html lang="ko"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width, initial-scale=1">
<title>Robot Monitor</title><style>
:root{color-scheme:dark;font-family:system-ui,-apple-system,sans-serif;background:#0b111a;color:#e4edf5}
*{box-sizing:border-box} body{margin:0 auto;max-width:3840px;padding:18px 22px}
.top{display:grid;grid-template-columns:repeat(3,minmax(0,1.2fr)) minmax(250px,.9fr);gap:16px;align-items:start}
section{min-width:0}.heading{display:flex;align-items:baseline;justify-content:space-between;gap:10px;margin-bottom:10px}
h2{font-size:13px;letter-spacing:.05em;text-transform:uppercase;color:#a6b9c9;margin:0;font-weight:650}.subtle{color:#73899b;font-size:11px}
.video{display:block;width:100%;aspect-ratio:848/530;object-fit:contain;background:#080e16;border-radius:5px}
.meta{font-size:11px;color:#839aab;margin-top:8px;line-height:1.5;overflow-wrap:anywhere}.mapping{margin-top:20px}.mapping iframe{display:block;width:100%;height:80vh;min-height:600px;border:1px solid #26394b;border-radius:8px}
.cell-panel,.robot-panel{min-width:0}.cell-panel{margin-top:20px}.cell-list{display:grid;grid-template-columns:repeat(auto-fit,minmax(220px,1fr));gap:0 24px;max-height:280px;overflow:auto;padding-right:6px}.cell-group{border-top:1px solid #263744;padding:10px 0}.cell-head{display:flex;align-items:center;justify-content:space-between;font-size:13px;font-weight:650}.count{font-size:12px;color:#8ee1c1;font-variant-numeric:tabular-nums}.object-row{display:grid;grid-template-columns:50px 1fr;gap:8px;padding:7px 0 0;font-size:12px;line-height:1.45}.object-id{color:#d5e5ef;font-weight:600}.object-detail{color:#98adbd;font-variant-numeric:tabular-nums}.object-detail span{display:block}.state-live{color:#8ee1c1}.state-stale{color:#d5ae79}.empty{color:#72899b;font-size:12px;padding:7px 0}
.robot-state{font-size:18px;font-weight:700;color:#8ee1c1;margin:0 0 12px}.robot-state.error{color:#ff9f8f}.robot-info{width:100%;border-collapse:collapse;font-size:12px;font-variant-numeric:tabular-nums}.robot-info th,.robot-info td{padding:6px 0;border-bottom:1px solid #23333f;vertical-align:top}.robot-info th{text-align:left;font-weight:500;color:#8299aa}.robot-info td{text-align:right;color:#e5eff6}.joints{display:grid;gap:5px;margin-top:12px}.joint{display:grid;grid-template-columns:24px 1fr 46px;gap:7px;align-items:center;font-size:11px;color:#9eb2c1}.track{height:4px;border-radius:4px;background:#263947;overflow:hidden}.fill{height:100%;background:#69d4b2;border-radius:4px}.joint-value{text-align:right;font-variant-numeric:tabular-nums}
@media(max-width:1200px){.top{grid-template-columns:repeat(2,minmax(0,1fr))}}
@media(max-width:800px){body{padding:12px}.top{grid-template-columns:repeat(2,minmax(0,1fr));gap:16px}.robot-panel{grid-column:1/-1}.mapping iframe{min-height:500px}}
@media(max-width:480px){.top{grid-template-columns:1fr}.robot-panel{grid-column:auto}}
</style></head><body>
<div class="top">
<section><div class="heading"><h2>Color</h2></div><img class="video" src="/stream/color" alt="카메라 영상 대기 중"><div id="camera" class="meta"></div></section>
<section><div class="heading"><h2>Depth</h2></div><img class="video" src="/stream/depth" alt="깊이 영상 대기 중"><div class="meta">검정색은 유효하지 않은 깊이입니다</div></section>
<section><div class="heading"><h2>Detection</h2></div><img class="video" src="/stream/segmentation" alt="검출 결과 대기 중"><div class="meta">객체별 마스크 · 박스 · ID · score</div></section>
<section class="robot-panel"><div class="heading"><h2>Robot state</h2></div><div id="robot-state" class="robot-state">대기 중</div><table class="robot-info"><tbody id="robot"></tbody></table><div id="joints" class="joints"></div></section>
</div>
<section class="cell-panel"><div class="heading"><h2>셀별 객체</h2><span id="object-total" class="subtle"></span></div><div id="cell-list" class="cell-list"><div class="empty">객체 정보 대기 중</div></div></section>
<div class="mapping"><iframe src="/mapping/" title="매핑 뷰어"></iframe></div>
<script>
const n=(x,d=3)=>Number.isFinite(x)?x.toFixed(d):'—';
function rows(id,items){const body=document.querySelector(id);body.replaceChildren();for(const [label,value] of items){const tr=document.createElement('tr');for(const [tag,text] of [['th',label],['td',value]]){const cell=document.createElement(tag);cell.textContent=text;tr.appendChild(cell)}body.appendChild(tr)}}
function updateRobot(data){const c=data.camera,r=data.robot,states={0:'Idle',2:'Servoing',3:'Picking',4:'Placing',5:'Error',6:'Scanning'};document.querySelector('#camera').textContent=c?`Frame ${c.sequence_id} · 중앙 깊이 ${c.center_depth_mm} mm`:'카메라 대기 중';const state=document.querySelector('#robot-state');state.textContent=states[data.state]||`Unknown (${data.state})`;state.classList.toggle('error',data.state===5);const vec=(v,unit)=>v?v.map(x=>n(x,1)).join(' / ')+' '+unit:'—';rows('#robot',[['위치 X / Y / Z',vec(r?.position_mm,'mm')],['Roll / Pitch / Yaw',vec(r?.rpy_deg,'deg')]]);const bars=document.querySelector('#joints');bars.replaceChildren();for(let i=0;i<6;i++){const x=r?.joints_deg[i],row=document.createElement('div');row.className='joint';const title=document.createElement('span');title.textContent=`J${i+1}`;const track=document.createElement('div');track.className='track';const fill=document.createElement('div');fill.className='fill';fill.style.width=(Number.isFinite(x)?Math.min(Math.abs(x)/180*100,100):0)+'%';track.appendChild(fill);const value=document.createElement('span');value.className='joint-value';value.textContent=Number.isFinite(x)?n(x,1)+'°':'—';row.append(title,track,value);bars.appendChild(row)}}
function renderCells(regions,objects){const container=document.querySelector('#cell-list');container.replaceChildren();const ids=[...new Set(regions.map(r=>r.id))].sort((a,b)=>a-b);const known=new Set(ids);const groups=ids.map(id=>({label:`셀 ${id}`,items:objects.filter(o=>o.picking_cell_id===id)}));const unassigned=objects.filter(o=>o.picking_cell_id==null||!known.has(o.picking_cell_id));if(unassigned.length)groups.push({label:'셀 미지정',items:unassigned});document.querySelector('#object-total').textContent=`총 ${objects.length}개 · 유지 중인 객체 포함`;if(!groups.length){const el=document.createElement('div');el.className='empty';el.textContent='저장된 셀이 없습니다';container.appendChild(el);return}for(const group of groups){const block=document.createElement('div');block.className='cell-group';const head=document.createElement('div');head.className='cell-head';const title=document.createElement('span');title.textContent=group.label;const count=document.createElement('span');count.className='count';count.textContent=`${group.items.length}개`;head.append(title,count);block.appendChild(head);if(!group.items.length){const empty=document.createElement('div');empty.className='empty';empty.textContent='객체 없음';block.appendChild(empty)}for(const o of group.items){const row=document.createElement('div');row.className='object-row';const id=document.createElement('div');id.className='object-id';id.textContent=`ID ${o.object_id}`;const detail=document.createElement('div');detail.className='object-detail';const xyz=document.createElement('span');xyz.textContent=`XYZ ${o.center_m.map(v=>n(v,2)).join(' / ')} m`;const status=document.createElement('span');status.className=o.observed?'state-live':'state-stale';status.textContent=o.observed?'검출됨':'미검출 · 마지막 위치';detail.append(xyz,status);row.append(id,detail);block.appendChild(row)}container.appendChild(block)}}
async function refreshRobot(){try{const response=await fetch('/api/snapshot',{cache:'no-store'});if(!response.ok)throw Error('robot');updateRobot(await response.json())}catch(e){document.querySelector('#robot-state').textContent='데이터 대기 중'}finally{setTimeout(refreshRobot,250)}}
async function refreshCells(){try{const [cells,objects]=await Promise.all([fetch('/mapping/picking-cells',{cache:'no-store'}),fetch('/mapping/objects/summary',{cache:'no-store'})]);if(!cells.ok||!objects.ok)throw Error('map');const [regionData,objectData]=await Promise.all([cells.json(),objects.json()]);renderCells(regionData.regions,objectData)}catch(e){document.querySelector('#cell-list').textContent='객체 정보를 불러오지 못했습니다';document.querySelector('#object-total').textContent=''}finally{setTimeout(refreshCells,500)}}refreshRobot();refreshCells();
</script></body></html>"""


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--shm-name", default="system_shm")
    parser.add_argument("--port", type=int, default=8000)
    args = parser.parse_args()
    shm = system_shm_py.SystemShm(args.shm_name, False, "WebViewer")
    camera, robot, state, track = shm.camera(), shm.pose(), shm.state(), shm.track()
    mapping_backend = MappingViewerBackend(shm)

    class Handler(BaseHTTPRequestHandler):
        def proxy_mapping(self, method):
            path = urlsplit(self.path).path.removeprefix('/mapping')
            allowed_get = {'/frame', '/points', '/pose', '/objects', '/objects/summary', '/mapping-mode', '/picking-cells', '/cells'}
            allowed_post = {'/mapping-mode', '/picking-cells', '/cells', '/command/reset', '/command/save', '/command/export-stl'}
            if path not in (allowed_get if method == 'GET' else allowed_post):
                self.send_error(404)
                return
            if method == 'POST':
                origin = self.headers.get('Origin')
                if origin and origin != f"http://{self.headers.get('Host', '')}":
                    self.send_error(403)
                    return
                try:
                    length = int(self.headers.get('Content-Length', '0'))
                except ValueError:
                    self.send_error(400)
                    return
                if length < 0 or length > 65536:
                    self.send_error(400)
                    return
                data = self.rfile.read(length)
            else:
                data = None
            try:
                status, kind, body = mapping_backend.handle(method, path, data or b'')
            except (OSError, ValueError, KeyError):
                status, kind, body = 503, 'text/plain; charset=utf-8', '매핑 모듈 연결 대기 중'.encode()
            self.send_response(status)
            self.send_header('Content-Type', kind)
            self.send_header('Content-Length', str(len(body)))
            self.send_header('Cache-Control', 'no-store')
            self.end_headers()
            self.wfile.write(body)

        def do_POST(self):
            if self.path.startswith('/mapping/'):
                self.proxy_mapping('POST')
            else:
                self.send_error(404)

        def do_GET(self):
            try:
                if self.path == '/mapping/':
                    body = Path(__file__).with_name('mapping_viewer.html').read_bytes()
                    self.send_response(200)
                    self.send_header('Content-Type', 'text/html; charset=utf-8')
                    self.send_header('Content-Length', str(len(body)))
                    self.end_headers()
                    self.wfile.write(body)
                    return
                if self.path.startswith('/mapping/'):
                    self.proxy_mapping('GET')
                    return
                if self.path == "/stream/segmentation":
                    self.send_response(200)
                    self.send_header("Content-Type", "multipart/x-mixed-replace; boundary=frame")
                    self.send_header("Cache-Control", "no-store")
                    self.end_headers()
                    sequence = 0
                    while True:
                        seg = track.read_segmentation()
                        if seg["sequence_id"] != sequence:
                            image = segmentation_image(seg)
                            if image is not None:
                                ok, encoded = cv2.imencode(".jpg", image, [cv2.IMWRITE_JPEG_QUALITY, 75])
                                if not ok:
                                    raise ValueError("JPEG encoding failed")
                                body = encoded.tobytes()
                                self.wfile.write(b"--frame\r\nContent-Type: image/jpeg\r\nContent-Length: "
                                                 + str(len(body)).encode() + b"\r\n\r\n" + body + b"\r\n")
                                sequence = seg["sequence_id"]
                        time.sleep(1 / 60)
                if self.path in ("/stream/color", "/stream/depth"):
                    kind = self.path.rsplit("/", 1)[-1]
                    self.send_response(200)
                    self.send_header(
                        "Content-Type", "multipart/x-mixed-replace; boundary=frame"
                    )
                    self.send_header("Cache-Control", "no-store")
                    self.end_headers()
                    sequence = 0
                    while True:
                        frame = camera.wait_next(sequence, timeout_ms=1000)
                        if frame is None:
                            continue
                        sequence = frame.sequence_id
                        image = encode_frame(frame, kind)
                        self.wfile.write(
                            b"--frame\r\nContent-Type: image/jpeg\r\nContent-Length: "
                            + str(len(image)).encode()
                            + b"\r\n\r\n"
                            + image
                            + b"\r\n"
                        )
                    return
                if self.path == "/":
                    body, kind = HTML.encode(), "text/html; charset=utf-8"
                elif self.path == "/api/snapshot":
                    body = json.dumps(
                        snapshot(camera, robot, state, track), allow_nan=False
                    ).encode()
                    kind = "application/json"
                else:
                    self.send_error(404)
                    return
                self.send_response(200)
                self.send_header("Content-Type", kind)
                self.send_header("Cache-Control", "no-store")
                self.send_header("Content-Length", str(len(body)))
                self.end_headers()
                self.wfile.write(body)
            except (BrokenPipeError, ConnectionResetError):
                pass
            except Exception as error:
                self.send_error(500, str(error))

        def log_message(self, format, *args):
            pass

    server = ThreadingHTTPServer(("127.0.0.1", args.port), Handler)
    print(f"Web viewer: http://127.0.0.1:{server.server_port}", flush=True)
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        server.server_close()


if __name__ == "__main__":
    main()

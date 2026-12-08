"""Read-only local web viewer for the running shared-memory processes."""

import argparse
from datetime import datetime
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import json
from pathlib import Path
import sys
import threading
import time

import cv2
import numpy as np
import system_shm_py

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "python/module_detection"))
from object_pose import T_FLANGE_CAMERA, base_from_flange, camera_rays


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
        "points": [],
        "camera_pose": None,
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
        aligned = robot.read_at(frame.timestamp_depth)
        if aligned is not None:
            transform = base_from_flange(aligned.pose) @ T_FLANGE_CAMERA
            result["camera_pose"] = transform.tolist()
            rows, cols = np.mgrid[0:530:10, 0:848:10]
            z = depth[rows, cols].astype(float).ravel() * 0.001
            rays = camera_rays()[rows, cols].reshape(-1, 2)
            valid = z > 0
            xyz = np.column_stack((rays[valid] * z[valid, None], z[valid]))
            xyz = xyz @ transform[:3, :3].T + transform[:3, 3]
            result["points"] = np.round(xyz, 4).tolist()
    return result


def log_snapshots(path, read_snapshot, stop):
    with open(path, "a", encoding="utf-8", buffering=1) as log:
        last_sequence = None
        while not stop.is_set():
            data = read_snapshot()
            camera = data["camera"]
            if camera is not None and camera["sequence_id"] != last_sequence:
                last_sequence = camera["sequence_id"]
                data.pop("now_us")
                data["timestamp_image"] = camera["timestamp_depth"]
                log.write(json.dumps(data, allow_nan=False) + "\n")
            if stop.wait(0.1):
                break


HTML = r"""<!doctype html>
<html lang="ko"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width, initial-scale=1">
<title>Robot Monitor</title><style>
:root { color-scheme: dark; font-family: system-ui, sans-serif; background: #0a111b; color: #e7eff7; }
* { box-sizing: border-box; }
body { margin: 0 auto; padding: clamp(14px, 1vw, 36px); max-width: 3840px; }
header { display: flex; align-items: center; justify-content: space-between; gap: 16px; }
h1 { font-size: clamp(24px, 1.1vw, 40px); margin: 0; }
h2 { font-size: clamp(14px, .58vw, 21px); color: #a4b8c9; margin: 0 0 12px; letter-spacing: .06em; }
small, .muted { color: #91a6b8; }
small { font-size: clamp(12px, .5vw, 18px); }
.grid { display: grid; grid-template-columns: repeat(2, minmax(0, 1fr)); gap: clamp(14px, .65vw, 24px); margin-top: 16px; align-items: start; }
.views { display: grid; grid-template-columns: repeat(3, minmax(260px, 1fr)); overflow-x: auto; margin-top: 16px; }
.views.scenes { grid-template-columns: repeat(2, minmax(360px, 1fr)); }
.views section { min-width: 0; }
.views .meta { padding: 0 8px; }
.views img, .views canvas.scene { border-radius: 0; }
.card { background: #142130; border: 1px solid #26394b; border-radius: 10px; padding: clamp(16px, .7vw, 26px); min-width: 0; }
img, canvas.scene { width: 100%; display: block; background: #080f18; border-radius: 5px; aspect-ratio: 848/530; object-fit: contain; }
table { width: 100%; border-collapse: collapse; font-size: clamp(13px, .52vw, 20px); font-variant-numeric: tabular-nums; }
th, td { padding: .48em .6em; border-bottom: 1px solid #253b4e; text-align: right; }
th:first-child, td:first-child { text-align: left; }
th { color: #93aabd; font-weight: 500; }
td { color: #edf5fb; }
.tablewrap { overflow-x: auto; }
.status { color: #69d7b1; }
.bad { color: #ff9f8f; }
.badge { font-size: clamp(12px, .5vw, 18px); padding: 5px 10px; border: 1px solid #385063; border-radius: 20px; }
.meta { display: flex; gap: 16px; flex-wrap: wrap; font-size: clamp(12px, .48vw, 18px); color: #9bb1c2; margin-top: 10px; }
.wide { grid-column: 1 / -1; }
.subgrid { display: grid; grid-template-columns: 1fr 1fr; gap: 20px; }
.bars { display: grid; gap: 8px; }
.barrow { display: grid; grid-template-columns: 3em 1fr 5em; gap: 8px; align-items: center; font-size: clamp(12px, .5vw, 19px); }
.track { height: .65em; border-radius: 8px; background: #293c4e; overflow: hidden; }
.fill { height: 100%; background: #57cbb3; border-radius: 8px; }
.val { text-align: right; font-variant-numeric: tabular-nums; }
.matrix td { font-family: monospace; }
@media (min-width: 2200px) {
  .grid { grid-template-columns: repeat(3, minmax(0, 1fr)); }
  .wide { grid-column: span 2; }
}
@media (max-width: 800px) {
  .grid, .subgrid { grid-template-columns: 1fr; }
  .wide { grid-column: auto; }
  header { align-items: flex-start; }
}
</style></head><body><header><div><span id="loop-timing" class="badge muted">뷰어 갱신 대기 중</span> <span id="connection" class="badge muted">연결 중</span></div></header>
<div class="views"><section><img src="/stream/color" alt="카메라 영상 대기 중"><div id="camera" class="meta"></div></section><section><img src="/stream/depth" alt="깊이 영상 대기 중"><div class="meta">검정색은 유효하지 않은 깊이입니다</div></section>
<section><img src="/stream/segmentation" alt="검출 결과 대기 중"><div class="meta">객체별 마스크 · 박스 · ID · score (영상과 프레임이 다를 수 있음)</div></section>
</div>
<div class="views scenes"><section><canvas class="scene" id="scene" width="848" height="530"></canvas><div class="meta">카메라 시점 · X 빨강 / Y 초록 / Z 파랑</div></section>
<section><canvas class="scene" id="scene-side" width="848" height="530"></canvas><div class="meta">카메라 기준 Y +500 mm / Z +500 mm · −Y 방향</div></section>
</div>
<div class="grid"><section class="card"><h2>ROBOT STATUS</h2><div class="tablewrap"><table><tbody id="robot"></tbody></table></div><h2 style="margin-top:22px">JOINT ANGLES · deg</h2><div id="joints" class="bars"></div><small>막대는 ±180° 기준 크기 (연속 각도는 180°를 넘을 수 있음)</small></section>
<section class="card wide"><h2>TRACK BUFFER · SELECTED OBJECT</h2><div class="subgrid"><div class="tablewrap"><table><tbody id="object"></tbody></table></div><div><h2>TRANSFORM · BASE → OBJECT</h2><div class="tablewrap"><table class="matrix"><thead><tr><th></th><th>X</th><th>Y</th><th>Z</th><th>위치 m</th></tr></thead><tbody id="matrix"></tbody></table></div></div></div></section></div>
<script>
let data=null;
function drawScene(canvas,side){const ctx=canvas.getContext('2d');ctx.fillStyle='#080f18';ctx.fillRect(0,0,848,530);if(!data)return;let pts=data.points||[], cam=data.camera_pose, obj=data.object.valid?data.object.pose:null;
if(!cam){ctx.fillStyle='#ffb694';ctx.fillText('Waiting for a robot pose at the depth timestamp',15,25);return}
// Orthographic camera view: keep the camera origin and scale fixed across frames.
let origin=cam.slice(0,3).map(r=>r[3]+(side ? 0.5*(r[1]+r[2]) : 0)),right=cam.slice(0,3).map(r=>r[0]),up=cam.slice(0,3).map(r=>side?-r[2]:-r[1]);
const scale=300; // pixels per metre
function project(p){let q=p.map((v,i)=>v-origin[i]);return [424+scale*q.reduce((a,v,i)=>a+v*right[i],0),265-scale*q.reduce((a,v,i)=>a+v*up[i],0)]}
ctx.fillStyle='#6cc3bc';for(let p of pts){let [x,y]=project(p);ctx.fillRect(x,y,1.5,1.5)}
function axes(m,label){let o=m.slice(0,3).map(r=>r[3]),a=project(o);['#ff6262','#62df85','#6a9dff'].forEach((color,i)=>{let end=o.map((v,j)=>v+.1*m[j][i]),b=project(end);ctx.strokeStyle=color;ctx.lineWidth=2;ctx.beginPath();ctx.moveTo(...a);ctx.lineTo(...b);ctx.stroke()});ctx.fillStyle='#fff';ctx.fillText(label,a[0]+4,a[1]-4)}
axes([[1,0,0,0],[0,1,0,0],[0,0,1,0],[0,0,0,1]],'BASE');if(cam)axes(cam,'CAMERA');if(obj)axes(obj,'OBJECT '+data.object.tracker_id);
}
function draw(){drawScene(document.querySelector('#scene'),false);drawScene(document.querySelector('#scene-side'),true)}
const n=(x,d=3)=>Number.isFinite(x)?x.toFixed(d):'—';
function rows(id,items){let body=document.querySelector(id);body.replaceChildren();for(const [label,value] of items){let tr=document.createElement('tr');for(const [tag,text] of [['th',label],['td',value]]){let cell=document.createElement(tag);cell.textContent=text;tr.appendChild(cell)}body.appendChild(tr)}}
function updateUI(){let c=data.camera,o=data.object,r=data.robot,states={0:'Idle',2:'Servoing',3:'Picking',4:'Placing',5:'Error'};document.querySelector('#camera').textContent=c?`Frame ${c.sequence_id}  ·  중앙 깊이 ${c.center_depth_mm} mm  ·  Color ${c.timestamp_color} µs  ·  Depth ${c.timestamp_depth} µs`:'카메라 대기 중';
let age=t=>t?`${n((data.now_us-t)/1000,0)} ms`:'—',vec=(v,unit)=>v?v.map(x=>n(x)).join('  /  ')+' '+unit:'—';
rows('#robot',[['상태',`${states[data.state]||'Unknown'} (${data.state})`],['프레임 / 데이터 경과',r?`${r.sequence_id} / ${age(r.timestamp_us)}`:'대기 중'],['위치 X / Y / Z',vec(r?.position_mm,'mm')],['Roll / Pitch / Yaw',vec(r?.rpy_deg,'deg')],['PC timestamp',r?`${r.timestamp_us} µs`:'—'],['Source timestamp',r?`${r.source_timestamp_ns} ns`:'—']]);
let bars=document.querySelector('#joints');bars.replaceChildren();for(let i=0;i<6;i++){let x=r?.joints_deg[i],row=document.createElement('div');row.className='barrow';let title=document.createElement('span');title.textContent=`J${i+1}`;let track=document.createElement('div');track.className='track';let fill=document.createElement('div');fill.className='fill';fill.style.width=(Number.isFinite(x)?Math.min(Math.abs(x)/180*100,100):0)+'%';track.appendChild(fill);let value=document.createElement('span');value.className='val';value.textContent=Number.isFinite(x)?n(x,1)+'°':'—';row.append(title,track,value);bars.appendChild(row)}
rows('#object',[['유효',o.valid?'Yes':'No'],['Tracker ID',String(o.tracker_id)],['프레임',String(o.sequence_id)],['결과 경과',age(o.timestamp_detected)],['영상 timestamp',`${o.timestamp_image} µs`],['검출 timestamp',`${o.timestamp_detected} µs`]]);
let matrix=document.querySelector('#matrix');matrix.replaceChildren();for(let i=0;i<4;i++){let tr=document.createElement('tr');let th=document.createElement('th');th.textContent=['X','Y','Z',''][i];tr.appendChild(th);for(let j=0;j<4;j++){let td=document.createElement('td');td.textContent=n(o.pose[i][j],5);tr.appendChild(td)}matrix.appendChild(tr)}}
let previousRefresh=null;
async function refresh(){const started=performance.now(),interval=previousRefresh===null?null:started-previousRefresh;previousRefresh=started;try{let r=await fetch('/api/snapshot',{cache:'no-store'});if(!r.ok)throw Error(r.status);data=await r.json();document.querySelector('#connection').textContent='● 연결됨';document.querySelector('#connection').className='badge status';updateUI();draw()}catch(e){document.querySelector('#connection').textContent='연결 끊김';document.querySelector('#connection').className='badge bad'}finally{const elapsed=performance.now()-started;document.querySelector('#loop-timing').textContent=`뷰어 갱신 ${n(elapsed,1)} ms · ${interval>0?n(1000/interval,1)+' Hz':'— Hz'}`;setTimeout(refresh,Math.max(0,100-elapsed))}}refresh();
</script></body></html>"""


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--shm-name", default="system_shm")
    parser.add_argument("--port", type=int, default=8000)
    parser.add_argument("--log-file", default=None, help="JSON Lines log path")
    args = parser.parse_args()
    shm = system_shm_py.SystemShm(args.shm_name, False, "WebViewer")
    camera, robot, state, track = shm.camera(), shm.pose(), shm.state(), shm.track()

    class Handler(BaseHTTPRequestHandler):
        def do_GET(self):
            try:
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
    log_path = Path(args.log_file) if args.log_file else Path(__file__).resolve().parents[1] / "Log" / datetime.now().strftime("viewer_%Y%m%d_%H%M%S.jsonl")
    log_path.parent.mkdir(parents=True, exist_ok=True)
    stop = threading.Event()
    logger = threading.Thread(target=log_snapshots, args=(
        log_path, lambda: snapshot(camera, robot, state, track), stop
    ))
    logger.start()
    print(f"Web viewer: http://127.0.0.1:{server.server_port}\nLog: {log_path}", flush=True)
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        stop.set()
        logger.join()
        server.server_close()


if __name__ == "__main__":
    main()

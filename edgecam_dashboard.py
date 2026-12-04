#!/usr/bin/env python3
"""EdgeCam RDK X5 dashboard proxy."""
import argparse
import json
import subprocess
import urllib.request
import urllib.error
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

PAGE = r'''<!doctype html><html lang="ru"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1"><title>EdgeCam RDK X5 · Центр управления</title><style>
:root{color-scheme:dark;--bg:#0a1018;--side:#101925;--panel:#172331;--line:#2a3a4c;--txt:#e9f1f8;--dim:#92a6bb;--mint:#37d6b0}*{box-sizing:border-box}body{margin:0;background:var(--bg);color:var(--txt);font:14px system-ui,Segoe UI,Arial,sans-serif}button{font:inherit;cursor:pointer}aside{width:234px;position:fixed;inset:0 auto 0 0;background:var(--side);border-right:1px solid var(--line);padding:22px 13px;display:flex;flex-direction:column}.logo{font-size:23px;font-weight:800;letter-spacing:.3px;padding:6px 13px 24px}.logo b{color:var(--mint)}.sub{font-size:11px;color:var(--dim);font-weight:400;letter-spacing:1.4px}.nav{width:100%;text-align:left;border:0;background:none;color:#b1c0cf;border-radius:9px;padding:13px 14px;margin:3px 0}.nav:hover{background:#203143}.nav.active{background:#1b3c42;color:var(--mint);font-weight:700}.sidefoot{margin-top:auto;color:var(--dim);font-size:12px;padding:12px}.content{margin-left:234px;min-height:100vh;padding:23px clamp(16px,3vw,42px)}header{display:flex;align-items:center;justify-content:space-between;gap:15px;margin-bottom:23px;flex-wrap:wrap}h1{font-size:23px;margin:0}h2{font-size:16px;margin:0 0 15px}.muted{color:var(--dim)}.pill{background:#163b34;color:var(--mint);padding:8px 13px;border-radius:40px;font-size:12px}.layout{display:grid;grid-template-columns:minmax(0,1.8fr) minmax(290px,1fr);gap:17px}.panel{background:var(--panel);border:1px solid var(--line);border-radius:14px;padding:19px;min-width:0}.video{width:100%;aspect-ratio:16/9;object-fit:contain;background:#030609;border-radius:8px}.plate{font-size:clamp(30px,4vw,52px);font-weight:850;letter-spacing:2px;margin:15px 0}.line{display:flex;justify-content:space-between;gap:12px;border-bottom:1px solid var(--line);padding:12px 0}.line:last-child{border:0}.value{font-weight:700;text-align:right}.chip{border:1px solid #38566a;border-radius:7px;padding:5px 9px;font-size:12px;color:#b8d1e0}.section{display:none}.section.active{display:block}.hint{line-height:1.7;color:var(--dim)}.kv{display:grid;grid-template-columns:repeat(2,minmax(0,1fr));gap:14px}.stat{padding:15px;border:1px solid var(--line);border-radius:10px}.stat strong{display:block;font-size:22px;margin-top:7px}table{width:100%;border-collapse:collapse}th,td{text-align:left;padding:12px;border-bottom:1px solid var(--line)}th{color:var(--dim);font-size:12px}.button{background:#1b3c42;color:var(--mint);border:1px solid #315d60;border-radius:8px;padding:10px 14px}.button:hover{background:#235459}pre{white-space:pre-wrap;word-break:break-word;color:#c7d8e7;line-height:1.65}.warning{color:#efc889}#stream-error{display:none;color:#efc889;margin-top:10px}@media(max-width:980px){.layout{grid-template-columns:1fr}}@media(max-width:650px){aside{position:static;width:auto;padding:10px}.logo{padding:8px}.menu{display:flex;overflow:auto}.nav{white-space:nowrap}.sidefoot{display:none}.content{margin-left:0;padding:15px}.kv{grid-template-columns:1fr}}
</style></head><body><aside><div class="logo">EdgeCam <b>RDK X5</b><div class="sub">EDGE ANPR · RDK X5</div></div><nav class="menu"><button class="nav active" data-tab="live">◉ &nbsp; Живое видео</button><button class="nav" data-tab="camera">◈ &nbsp; Камера</button><button class="nav" data-tab="anpr">▣ &nbsp; Распознавание</button><button class="nav" data-tab="events">☷ &nbsp; События</button><button class="nav" data-tab="network">⌁ &nbsp; Сеть</button><button class="nav" data-tab="system">⚙ &nbsp; Система</button></nav><div class="sidefoot">EdgeCam RDK X5 · Pilot UI<br>Режим наблюдения · Шлагбаум отключён</div></aside>
<div class="content"><header><div><h1 id="heading">Живое видео</h1><div class="muted">Единая панель управления камерой и ANPR</div></div><span class="pill" id="connection">● Подключение к ANPR…</span></header>
<section id="live" class="section active"><div class="layout"><div class="panel"><h2>Камера · Онлайн <span class="chip" style="float:right">MJPEG</span></h2><img id="stream" class="video" src="/stream.mjpg" alt="Видеопоток"><div id="stream-error">Поток недоступен. Проверьте сервер ANPR на порту 8088.</div><p class="hint">Изображение и рамки поступают из действующего ANPR-сервера.</p></div><div class="panel"><h2>Последнее распознавание</h2><div class="plate" id="plate">—</div><span class="chip" id="decision">Ожидание</span><div style="margin-top:20px"><div class="line"><span class="muted">Уверенность детектора</span><span class="value" id="score">—</span></div><div class="line"><span class="muted">YOLO</span><span class="value" id="yolo">—</span></div><div class="line"><span class="muted">Обработка кадра</span><span class="value" id="frame">—</span></div><div class="line"><span class="muted">Голоса</span><span class="value" id="votes">—</span></div><div class="line"><span class="muted">Шлагбаум</span><span class="value">Отключён</span></div></div></div></div></section>
<section id="camera" class="section"><div class="panel"><h2>Настройки изображения</h2><p class="hint">Реальные параметры USB-камеры. Изменения применяются после нажатия «Применить».</p><div id="camera-controls" class="kv"></div><p id="camera-message" class="hint"></p><button class="button" onclick="loadCamera()">Обновить значения</button></div></section>
<section id="anpr" class="section"><div class="panel"><h2>Распознавание номеров</h2><div class="kv"><div class="stat"><span class="muted">Модель детектора</span><strong style="font-size:16px">YOLOv8n · CPU</strong></div><div class="stat"><span class="muted">OCR</span><strong style="font-size:16px">PaddleOCR · BPU</strong></div><div class="stat"><span class="muted">Результат</span><strong id="anpr-plate">—</strong></div><div class="stat"><span class="muted">Статус</span><strong id="anpr-status" style="font-size:16px">—</strong></div></div><p class="hint">ROI и пороги распознавания задаются параметрами запуска ANPR.</p></div></section>
<section id="events" class="section"><div class="panel"><h2>Журнал текущей сессии</h2><p class="hint">Временный журнал в браузере, до 100 записей. После обновления страницы записи исчезнут.</p><table><thead><tr><th>Время</th><th>Номер</th><th>Статус</th></tr></thead><tbody id="rows"></tbody></table></div></section>
<section id="network" class="section"><div class="panel"><h2>Сетевое подключение</h2><p class="hint">Панель доступна через SSH-туннель. Сетевые настройки RDK X5 из веб-интерфейса не изменяются.</p><div class="line"><span>Dashboard (на RDK)</span><span class="value">127.0.0.1:8091</span></div><div class="line"><span>ANPR (на RDK)</span><span class="value">127.0.0.1:8088</span></div></div></section>
<section id="system" class="section"><div class="panel"><h2>Состояние системы</h2><p class="hint">Текущая версия панели — пилотный интерфейс.</p><div class="line"><span>Платформа</span><span class="value">D-Robotics RDK X5</span></div><div class="line"><span>Режим</span><span class="value">Только мониторинг</span></div><div class="line"><span>Открытие шлагбаума</span><span class="value warning">Заблокировано</span></div></div></section></div>
<script>
const names={live:'Живое видео',camera:'Камера',anpr:'Распознавание',events:'События',network:'Сеть',system:'Система'};let lastKey='';let lastConfirmed='';
function put(id,t){document.getElementById(id).textContent=t}
for(const btn of document.querySelectorAll('.nav'))btn.addEventListener('click',()=>{document.querySelectorAll('.nav,.section').forEach(e=>e.classList.remove('active'));btn.classList.add('active');document.getElementById(btn.dataset.tab).classList.add('active');put('heading',names[btn.dataset.tab]);if(btn.dataset.tab==='camera')loadCamera()});
document.getElementById('stream').addEventListener('error',()=>{document.getElementById('stream-error').style.display='block'});
const specs=[['auto_exposure','Экспозиция: 1 ручная / 3 авто',1,3],['exposure_time_absolute','Выдержка',1,10000],['gain','Усиление',1,240],['brightness','Яркость',-64,64],['contrast','Контраст',0,95],['saturation','Насыщенность',0,255],['gamma','Гамма',64,300],['sharpness','Резкость',0,7],['white_balance_automatic','Автобаланс белого (0/1)',0,1],['focus_automatic_continuous','Автофокус (0/1)',0,1],['focus_absolute','Фокус',0,1023],['jpeg_quality','Качество JPEG',35,95],['preview_width','Ширина предпросмотра',320,1920],['preview_fps','FPS предпросмотра',1,30]];
async function loadCamera(){let root=document.getElementById('camera-controls');root.textContent='Загрузка…';try{let r=await fetch('/camera/settings.json',{cache:'no-store'}),d=await r.json();if(!r.ok)throw Error(d.error||r.status);root.replaceChildren();for(let [key,title,min,max] of specs){let val=d.camera?.[key]??d.preview?.[key];if(val===undefined)continue;let card=document.createElement('div');card.className='stat';let lab=document.createElement('label');lab.textContent=title;lab.style.display='block';lab.style.marginBottom='10px';let range=document.createElement('input');range.type='range';range.min=min;range.max=max;range.value=val;range.style.width='100%';let num=document.createElement('input');num.type='number';num.min=min;num.max=max;num.value=val;num.style.cssText='width:90px;background:#101925;color:#fff;border:1px solid #38566a;border-radius:5px;padding:7px';range.oninput=()=>num.value=range.value;num.oninput=()=>range.value=num.value;let btn=document.createElement('button');btn.className='button';btn.textContent='Применить';btn.style.marginLeft='10px';btn.onclick=async()=>{try{let v=Number(num.value);if(!Number.isInteger(v)||v<min||v>max)throw Error('Недопустимое значение');let resp=await fetch('/camera/settings.json',{method:'POST',headers:{'Content-Type':'application/json'},body:JSON.stringify({[key]:v})});let out=await resp.json();if(!resp.ok||!out.ok)throw Error(out.error||'Ошибка применения');document.getElementById('camera-message').textContent='Применено: '+title+' = '+v;await loadCamera()}catch(e){document.getElementById('camera-message').textContent='Ошибка: '+e.message}};card.append(lab,range,document.createElement('div'));card.append(num,btn);root.append(card)}}catch(e){root.textContent='Настройки недоступны: '+e.message}}
async function refresh(){try{let r=await fetch('/result.json?ts='+Date.now(),{cache:'no-store'});if(!r.ok)throw Error('HTTP '+r.status);let d=await r.json();put('connection','● ANPR подключён');let p=d.plate||d.candidate||'—',s=d.status||'—';if(d.last_confirmed)lastConfirmed=d.last_confirmed;else if(d.candidate)lastConfirmed=d.candidate;put('plate',lastConfirmed||p);put('decision',s);put('anpr-plate',lastConfirmed||p);put('anpr-status',s);put('yolo',typeof d.yolo_ms==='number'?d.yolo_ms.toFixed(1)+' мс':'—');put('frame',typeof d.frame_ms==='number'?d.frame_ms.toFixed(1)+' мс':'—');let det=(d.detections||[])[0];put('score',det&&typeof det.score==='number'?(det.score*100).toFixed(1)+'%':'—');put('votes',Object.entries(d.votes||{}).map(([k,v])=>k+': '+v).join(' · ')||'—');let key=p+'|'+s;if(p!=='—'&&key!==lastKey){lastKey=key;let tr=document.createElement('tr');for(let v of [new Date().toLocaleTimeString('ru-RU'),p,s]){let td=document.createElement('td');td.textContent=v;tr.appendChild(td)}document.getElementById('rows').prepend(tr);while(document.getElementById('rows').children.length>100)document.getElementById('rows').lastChild.remove()}}catch(e){put('connection','● Нет связи с ANPR')}}refresh();setInterval(refresh,1000);
</script></body></html>'''

class Handler(BaseHTTPRequestHandler):
    def do_GET(self):
        route = self.path.split('?', 1)[0]
        if route == '/':
            payload = PAGE.encode('utf-8')
            self.send_response(200)
            self.send_header('Content-Type', 'text/html; charset=utf-8')
            self.send_header('Content-Length', str(len(payload)))
            self.end_headers()
            self.wfile.write(payload)
            return
        if route == '/camera-info.json':
            try:
                run = subprocess.run(['v4l2-ctl', '-d', '/dev/video0', '--list-ctrls'], capture_output=True, text=True, timeout=5)
                payload = json.dumps({'controls': run.stdout if run.returncode == 0 else '', 'error': run.stderr if run.returncode else ''}, ensure_ascii=False).encode('utf-8')
                self.send_response(200 if run.returncode == 0 else 503)
            except Exception as exc:
                payload = json.dumps({'error': str(exc)}, ensure_ascii=False).encode('utf-8')
                self.send_response(503)
            self.send_header('Content-Type', 'application/json; charset=utf-8')
            self.send_header('Content-Length', str(len(payload)))
            self.end_headers()
            self.wfile.write(payload)
            return
        if route == '/camera/settings.json':
            return self.proxy_settings_get()
        if route not in ('/result.json', '/stream.mjpg'):
            self.send_error(404)
            return
        try:
            with urllib.request.urlopen(f'http://127.0.0.1:{self.server.upstream_port}{route}', timeout=12) as response:
                self.send_response(response.status)
                self.send_header('Content-Type', response.headers.get('Content-Type', 'application/octet-stream'))
                self.send_header('Cache-Control', 'no-store')
                self.end_headers()
                while True:
                    chunk = response.read(16384)
                    if not chunk:
                        break
                    self.wfile.write(chunk)
        except (BrokenPipeError, ConnectionResetError):
            pass
        except Exception as exc:
            print('Upstream error:', repr(exc), flush=True)
            try:
                self.send_error(502, 'ANPR live server unavailable')
            except (BrokenPipeError, ConnectionResetError):
                pass

    def proxy_settings_get(self):
        try:
            with urllib.request.urlopen(f'http://127.0.0.1:{self.server.upstream_port}/camera/settings.json', timeout=6) as response:
                payload=response.read(16384)
            self.send_response(200)
        except Exception as exc:
            payload=json.dumps({'error':str(exc)}).encode('utf-8')
            self.send_response(502)
        self.send_header('Content-Type','application/json; charset=utf-8')
        self.send_header('Content-Length',str(len(payload)))
        self.end_headers()
        self.wfile.write(payload)

    def do_POST(self):
        if self.path != '/camera/settings.json' or self.client_address[0] != '127.0.0.1':
            self.send_error(403)
            return
        origin=self.headers.get('Origin','')
        if origin and origin not in (f'http://127.0.0.1:{self.headers.get("Host", "").split(":")[-1]}', f'http://localhost:{self.headers.get("Host", "").split(":")[-1]}'):
            self.send_error(403)
            return
        try:
            n=int(self.headers.get('Content-Length','0'))
            if not 0<n<=1024: raise ValueError('Invalid request length')
            data=self.rfile.read(n)
            req=urllib.request.Request(f'http://127.0.0.1:{self.server.upstream_port}/camera/settings.json',data=data,headers={'Content-Type':'application/json'},method='POST')
            with urllib.request.urlopen(req,timeout=8) as response:
                payload=response.read(16384)
            code=200
        except urllib.error.HTTPError as exc:
            code=exc.code
            payload=exc.read(16384)
        except Exception as exc:
            code=502
            payload=json.dumps({'ok':False,'error':str(exc)}).encode()
        self.send_response(code)
        self.send_header('Content-Type','application/json; charset=utf-8')
        self.send_header('Content-Length',str(len(payload)))
        self.end_headers()
        self.wfile.write(payload)

    def log_message(self, fmt, *args):
        if not getattr(self,'path','').startswith('/result.json'):
            super().log_message(fmt, *args)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--port', type=int, default=8091)
    parser.add_argument('--upstream-port', type=int, default=8088)
    args = parser.parse_args()
    server = ThreadingHTTPServer(('127.0.0.1', args.port), Handler)
    server.upstream_port = args.upstream_port
    print(f'DASHBOARD READY: http://127.0.0.1:{args.port}/', flush=True)
    print(f'ANPR source: http://127.0.0.1:{args.upstream_port}/', flush=True)
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        server.server_close()

if __name__ == '__main__':
    main()

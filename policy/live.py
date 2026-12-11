"""Current-frame Qwen selection and RGB-D/encoder-only batch control."""
import base64
import os
import hashlib
import json
import re
import time
import urllib.error
import urllib.request
from pathlib import Path

import cv2
import numpy as np
from a3_batch_skills.rgbd_localization import LocalizationFailure
from a3_continuability.sensor_batch_loop import EncoderMotion, SensorBatchLoop
from a3_continuability.sensor_boundary import needs_sensor_refresh

from run_io import save as write
from visual_targets import ReleaseWindow, centers, menu_image, project, proposals, resolve

DEFAULT_MODEL="qwen-token-plan/qwen3.8-flash"


class NoRedirect(urllib.request.HTTPRedirectHandler):
    def redirect_request(self,*args):
        return None

class VisionAPI:
    def __init__(self,out,call_limit=8):
        self.key=os.environ.get("OPENAI_API_KEY","").strip()
        base=os.environ.get("OPENAI_BASE_URL","").strip().rstrip("/")
        if not self.key or not base:
            raise ValueError("Agent mode requires OPENAI_API_KEY and OPENAI_BASE_URL")
        from urllib.parse import urlsplit
        parsed=urlsplit(base)
        if parsed.scheme not in ("http","https") or not parsed.hostname or parsed.username or parsed.password or parsed.query or parsed.fragment:
            raise ValueError("OPENAI_BASE_URL must be an HTTP(S) API base URL")
        self.url=base+"/chat/completions"
        self.model=os.environ.get("OPENAI_MODEL",DEFAULT_MODEL)
        self.http=urllib.request.build_opener(urllib.request.ProxyHandler({}),NoRedirect())
        self.out=out
        self.calls=[]
        self.call_limit=call_limit

    def ask(self,stage,prompt,bgr):
        h,w=bgr.shape[:2]
        frame=cv2.resize(bgr,(528,round(528*h/w)),interpolation=cv2.INTER_AREA)
        ok,jpg=cv2.imencode('.jpg',frame,[cv2.IMWRITE_JPEG_QUALITY,82])
        if not ok:
            raise ValueError('image encoding failed')
        return self.ask_jpeg(stage,prompt,jpg.tobytes())

    def ask_jpeg(self,stage,prompt,image,*,max_attempts=2,read_timeout_s=90,decision_deadline_s=150):
        payload=json.dumps(dict(model=self.model,temperature=0,max_tokens=250,stream=True,
            stream_options=dict(include_usage=True),
            messages=[dict(role='user',content=[dict(type='text',text=prompt),
                  dict(type='image_url',image_url=dict(url='data:image/jpeg;base64,'+base64.b64encode(image).decode()))])])).encode()
        for attempt in range(1,max_attempts+1):
            if len(self.calls)>=self.call_limit:
                raise RuntimeError('pilot API budget exhausted')
            log=dict(stage=stage,attempt=attempt,image_sha256=hashlib.sha256(image).hexdigest(),
                     prompt_sha256=hashlib.sha256(prompt.encode()).hexdigest(),model=self.model,usage=None)
            self.calls.append(log)
            (self.out/f'api_{len(self.calls):02d}.jpg').write_bytes(image)
            start=time.monotonic()
            try:
                req=urllib.request.Request(self.url,payload,headers={'Authorization':'Bearer '+self.key,'Content-Type':'application/json'})
                with self.http.open(req,timeout=read_timeout_s) as resp:
                    if resp.headers.get('x-request-id'):
                        log['request_id']=resp.headers.get('x-request-id')
                    if 'text/event-stream' in resp.headers.get('Content-Type',''):
                        parts=[]
                        for line in resp:
                            if time.monotonic()-start>decision_deadline_s:
                                raise TimeoutError('image decision deadline')
                            if line.startswith(b'data:'):
                                event=line[5:].strip()
                                if event==b'[DONE]':
                                    break
                                if event:
                                    message=json.loads(event)
                                    if 'completion_id' not in log and message.get('id'):
                                        log['completion_id']=message['id']
                                    if isinstance(message.get('usage'),dict):
                                        log['usage']=message['usage']
                                    chunks=message.get('choices') or []
                                    parts.extend(c.get('delta',{}).get('content') or '' for c in chunks)
                        answer=''.join(parts)
                    else:
                        message=json.load(resp)
                        if message.get('id'):
                            log['completion_id']=message['id']
                        log['usage']=message.get('usage')
                        answer=message['choices'][0]['message']['content']
                match=re.search(r'\{[^{}]*\}',answer)
                result=json.loads(match.group()) if match else None
                if not isinstance(result,dict):
                    raise ValueError('expected a JSON object')
                log['answer']=result
                return result
            except (urllib.error.URLError,TimeoutError,ValueError) as exc:
                log['error']=type(exc).__name__
                if isinstance(exc,urllib.error.HTTPError):
                    log['http_status']=exc.code
                    if exc.code<500 and exc.code not in (408,429):
                        raise
                if attempt==max_attempts:
                    raise
            finally:
                log['elapsed_s']=round(time.monotonic()-start,2)
                write(self.out/'api.json',self.calls)

def coarse_in_tray(uv1000,frame,box):
    xy=np.asarray(uv1000,dtype=float)
    if xy.shape!=(2,) or not np.isfinite(xy).all() or np.any(xy<0) or np.any(xy>1000):
        return False
    h,w=frame.rgb.shape[:2]
    uv=xy*np.array([w,h])/1000
    local=np.array([[a*box.inner_half_size[0],b*box.inner_half_size[1],0.]
                      for a,b in ((-1,-1),(1,-1),(1,1),(-1,1))])
    world=local@box.rotation.T+box.position
    world[:,2]=box.rim_z
    poly=np.float32([project(frame,p) for p in world])
    return cv2.pointPolygonTest(poly,tuple(uv),True)>=-.025*min(h,w)

def select_from_image(api,packet,scene,goals,rng):
    frame=packet.rgbd.frames[0]
    image=cv2.cvtColor(frame.rgb,cv2.COLOR_RGB2BGR)
    raw=api.ask('raw_front','机器人桌面。要从密集料盘的一列开口处夹走五片，放到另一个盒中的空段。只看图估计抓、放中心。返回 JSON，pick 和 place 各为 [x,y]，图左上为 [0,0]，右下为 [1000,1000]。',image)
    verified=(coarse_in_tray(raw.get('pick'),frame,scene.source_box)
              and coarse_in_tray(raw.get('place'),frame,scene.target_box))
    if not verified:
        raise LocalizationFailure('Raw Qwen proposal did not identify both measured tray regions')
    marked,mapping,pixels=menu_image(packet,goals,rng)
    if not all(mapping.values()):
        raise LocalizationFailure('No in-frame source and destination labels')
    reply=api.ask('annotated_front','黄色圈标的是可抓五片组。青色圈标的是可放空段。圈旁黑底字母是标签。选画面最靠左的黄色圈为 pick，最靠上的青色圈为 place；另外报告最靠下的青色圈为 bottom。只回三个字段的 JSON，每个值一个字母。',marked)
    # A legal label can still designate a different region than requested.
    # Ask the model again on enlarged views; never substitute a preferred label.
    left=min(pixels['pick'],key=lambda x:pixels['pick'][x][0])
    top=min(pixels['place'],key=lambda x:pixels['place'][x][1])
    initial_reply=reply.copy()
    if reply.get('pick')!=left or reply.get('place')!=top:
        panels=[]
        for kind in ('pick','place'):
            pts=np.asarray(list(pixels[kind].values()))
            lo=np.maximum(np.floor(pts.min(0)-38).astype(int),0)
            hi=np.minimum(np.ceil(pts.max(0)+45).astype(int),[marked.shape[1],marked.shape[0]])
            roi=marked[lo[1]:hi[1],lo[0]:hi[0]]
            hh,ww=roi.shape[:2]
            scale=240/max(hh,ww)
            roi=cv2.resize(roi,(max(1,round(ww*scale)),max(1,round(hh*scale))))
            panel=np.zeros((240,240,3),np.uint8)
            panel[:roi.shape[0],:roi.shape[1]]=roi
            panels.append(panel)
        reply=api.ask('check_named_regions','左图选圆心最靠左的黄色圈，右图选圆心最高的青色圈。另读出右图圆心最低的青色圈。只回 JSON：pick、place、bottom 三个字母。',np.hstack(panels))
        if reply.get('pick')!=left or reply.get('place')!=top:
            raise LocalizationFailure('Qwen selection conflicts with the requested visible region')
    goal=resolve(reply,mapping,goals)
    # Diagnostic only: intersect each coarse bearing with the measured target
    # plane and compare it to the final fitted center in that plane.
    offsets={}
    for kind,point,normal in zip(('pick','place'),centers(goal),
                                  (goal.source_rotation[:,2],goal.target_rotation[:,2])):
        h,w=frame.rgb.shape[:2]
        uv=np.asarray(raw[kind])*np.array([w,h])/1000
        ray=frame.world_from_optical[:3,:3]@np.linalg.solve(frame.intrinsic,np.r_[uv+.5,1.])
        origin=frame.world_from_optical[:3,3]
        denom=normal@ray
        if abs(denom)>1e-6:
            distance=(point-origin)@normal/denom
            if distance>0:
                offsets[kind]=float(1000*np.linalg.norm(origin+distance*ray-point))
    return goal,dict(raw=raw,letters=reply,first_letters=initial_reply,menu=mapping,pixels=pixels,coarse_in_trays=verified,
                     coarse_to_selected_center_mm=offsets,
                     top_check=reply.get('place')==min(pixels['place'],key=lambda x:pixels['place'][x][1]),
                     bottom_check=reply.get('bottom')==max(pixels['place'],key=lambda x:pixels['place'][x][1]))

class ImageLoop(SensorBatchLoop):
    def __init__(self,motion,spec,api,report,batches,measure_edges=False):
        super().__init__(motion,spec,source_column='auto',max_batches=batches,refine=True,placement_planning=True)
        self.api,self.report=api,report
        self.rng=np.random.default_rng(2085)
        self.pending=None
        self.approved=None
        self.release=ReleaseWindow()
        self.measure_edges=measure_edges
        self.edge_time=None
        self.edge_cache={}

    def metric_goal(self,packet,scene,goal):
        if not self.measure_edges:
            return goal
        from lateral import apply_measurement,top_edge_center
        if self.edge_time!=packet.timestamp:
            self.edge_time=packet.timestamp
            self.edge_cache.clear()
        col=goal.source_column
        if col not in self.edge_cache:
            self.edge_cache[col]=top_edge_center(packet.rgbd,scene.source_box,self.spec,goal)
        return apply_measurement(packet,scene,self.spec,goal,self.edge_cache[col])

    def _make_goal(self,packet,scene,index,column):
        if self.approved!=(column,index):
            raise LocalizationFailure('Not the currently approved visual target')
        return self.metric_goal(packet,scene,super()._make_goal(packet,scene,index,column))

    def choose_pick(self,packet,scene):
        if self.pending is None:
            def reachable(goal):
                return self.reachable_pick(goal,packet.observation['observation.state'])
            remaining=None if len(self.completed)%2==0 else {self.completed[-1].index^1}
            goals,errors=proposals(packet,scene,self.spec,self.completed,self.source_column,reachable,remaining,
                                   refine=lambda g:self.metric_goal(packet,scene,g))
            if not goals:
                self.view_focus='source_entry' if any('five-cookie' in s for s in errors) else 'target_empty'
                self.blocked_region=next(iter(remaining)) if remaining else 0
                raise LocalizationFailure('; '.join(errors) or 'No current visible candidates')
            goal,receipt=select_from_image(self.api,packet,scene,goals,self.rng)
            self.pending=goal
            self.report['selections'].append(dict(receipt,source=goal.source_column,region=goal.index,
                                at=packet.timestamp,positions=goal.source_positions))
            # The response is intent only. Motion starts on a new synchronized frame.
            return
        if packet.timestamp<=self.pending.timestamp:
            return
        previous=self.pending
        self.pending=None
        self.approved=(previous.source_column,previous.index)
        try:
            current=self._make_goal(packet,scene,previous.index,previous.source_column)
            max_center_drift=max(np.linalg.norm(a-b) for a,b in zip(centers(previous),centers(current)))
            angle=max(np.arccos(np.clip((np.trace(a.T@b)-1)/2,-1,1)) for a,b in (
                (previous.source_rotation,current.source_rotation),(previous.target_rotation,current.target_rotation)))
            self.report['refresh'].append(dict(t=packet.timestamp,center_drift_mm=1000*max_center_drift,
                                             angle_deg=np.rad2deg(angle)))
            if max_center_drift>.003 or angle>np.deg2rad(3):
                raise LocalizationFailure('Geometry changed during model decision; reacquire')
            super().choose_pick(packet,scene)
            command=dict(source=self.goal.source_column,region=self.goal.index,pick_m=centers(self.goal)[0])
            if self.measure_edges:
                measurement=self.edge_cache[self.goal.source_column]
                command.update(lateral_correction_mm=measurement['lateral_correction_m']*1000,
                               supporting_faces=len({s['slab'] for s in measurement['supports']}),
                               supporting_views=len({s['camera'] for s in measurement['supports']}))
            self.report['executed_goals'].append(command)
        finally:
            self.approved=None

    def act(self,packet,*,fresh=True):
        if self.phase!='VERIFY':
            return super().act(packet,fresh=fresh)
        self.age+=1
        self.steps+=1
        if fresh:
            scene=self.scene_from(packet)
            indices=[g.index for g in [*self.completed,self.goal]]
            row=self.release.update(packet,scene,self.spec,indices)
            self.report['verification'].append(dict(t=packet.timestamp,**row))
            if row['verdict']=='pass':
                self.completed.append(self.goal)
                self.emit('visual_batch_verified',batches=len(self.completed))
                if len(self.completed)==self.max_batches:
                    self.transition('DONE')
                else:
                    self.source_column=self.goal.source_column
                    self.goal=None
                    self.view_attempt=0
                    self.view_focus='source_entry'
                    self.blocked_region=None
                    self.release=ReleaseWindow()
                    self._locate_after_observation('verified_batch_boundary')
            elif row['verdict']=='fail':
                self.fail(row['reason'])
        if self.phase=='VERIFY' and self.age>=50:
            if self.view_attempt>=3 or self.scene is None:
                self.fail('Release unconfirmed after bounded observation; hold')
            else:
                self.view_attempt+=1
                self.release=ReleaseWindow()
                try:
                    self.start_observation(packet,verify=True)
                except LocalizationFailure as exc:
                    self.fail(str(exc))
        return self.motion.hold(self.opening)

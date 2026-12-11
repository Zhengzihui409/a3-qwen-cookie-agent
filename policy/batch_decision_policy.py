"""Shared sensor-only action menu above the unchanged variable-batch executor."""
from dataclasses import replace
import cv2
import numpy as np
from a3_batch_skills.rgbd import unproject
from a3_batch_skills.rgbd_localization import LocalizationFailure
from batch_candidates import BatchGoal, inventory, sources
from qwen_recovery import wider_grasp
from visual_targets import project
from batch_decider import select


def camera_board(packet,scene,trays,spec):
    labels=[]
    for c in sorted({o.column for o in scene.source_cookies if o.column is not None}):
        pts=[o.position for o in scene.source_cookies if o.column==c]
        labels.append((f"S{c}",np.mean(pts,axis=0),(0,225,255)))
    for tid,tray in trays.items():
        b=tray.target_box
        for j,x in enumerate(np.unique(np.asarray(spec["target_slots_local"])[:,0]),1):
            labels.append((f"{tid}C{j}",b.position+b.rotation@np.array([x,0.,spec["floor_offset_m"]]),(255,230,30)))
    panels=[]
    for f,size in zip(packet.rgbd.frames,(480,240,240)):
        img=cv2.resize(cv2.cvtColor(f.rgb,cv2.COLOR_RGB2BGR),(size,size))
        for label,pt,color in labels:
            try:uv=project(f,pt)*np.array([size/f.rgb.shape[1],size/f.rgb.shape[0]])
            except LocalizationFailure:continue
            if not np.isfinite(uv).all() or not np.all((uv>=2)&(uv<size-2)):continue
            xy=tuple(np.rint(uv).astype(int));cv2.circle(img,xy,3,color,1)
            org=(max(2,min(size-35,xy[0]+3)),max(14,xy[1]-2))
            cv2.putText(img,label,org,cv2.FONT_HERSHEY_SIMPLEX,.42,(0,0,0),3)
            cv2.putText(img,label,org,cv2.FONT_HERSHEY_SIMPLEX,.42,color,1)
        panels.append(img)
    ok,jpeg=cv2.imencode(".jpg",np.hstack([panels[0],np.vstack(panels[1:])]),[cv2.IMWRITE_JPEG_QUALITY,82])
    if not ok:raise RuntimeError("Could not encode decision views")
    return jpeg.tobytes()


def install(module,mode,quotas,out,*,view_feedback=False,study=None):
    parent=module.ImageLoop
    class DecisionLoop(parent):
        def __init__(self,*args,**kw):
            super().__init__(*args,**kw)
            self.tray_anchors={};self.tray_caches={};self.trays_seen={};self.selected_tray=None
            self.decision_turn=0;self.batch_history=[];self.tray_verified={};self.last_policy_error=None
            self.decision_views=0
            self.feedback=None
            if view_feedback or study is not None:
                from view_feedback import ViewFeedback
                self.feedback=ViewFeedback()

        def scene_from(self,packet):
            scene=self.fit_decision_scene(packet)
            if self.feedback is not None:
                self.feedback.observe_fits(self,packet,scene)
            if study is not None:study.scene(self,packet,scene)
            return scene

        def fit_decision_scene(self,packet):
            if not quotas or len(quotas)==1:
                s=super().scene_from(packet)
                self.trays_seen={"T1":s} if s is not None else {}
                return s
            from rotated_bins import detect_bins
            self.localizer._boxes=self.normal_fit
            try:base=self.localizer.observe(packet.rgbd)
            except LocalizationFailure as exc:
                self.trays_seen={};self.visual_error=str(exc);return None
            fits=detect_bins(packet,self.spec,base.source_box,base.table_z)
            if not any(np.linalg.norm(b.position-base.target_box.position)<.009 for b in fits):
                fits.append(base.target_box)
            seen={}
            clouds=[unproject(f) for f in packet.rgbd.frames]
            for b in sorted(fits,key=lambda t:tuple(t.position[:2].round(3))):
                key=min(self.tray_anchors,key=lambda k:np.linalg.norm(self.tray_anchors[k].position-b.position),default=None)
                if key is None or np.linalg.norm(b.position-self.tray_anchors[key].position)>.012:
                    if len(self.tray_anchors)>=len(quotas):continue
                    key=f"T{len(self.tray_anchors)+1}";self.tray_anchors[key]=b
                if key in seen:continue
                if np.sum(b.rotation[:,:2]*self.tray_anchors[key].rotation[:,:2])<0:
                    b=replace(b,rotation=b.rotation@np.diag([-1.,-1.,1.]))
                objs=[]
                for f,xyz in zip(packet.rgbd.frames,clouds):
                    for o in self.localizer._cookies(f,xyz,b,source=False):
                        if all(np.linalg.norm(o.position-other.position)>.0045 for other in objs):objs.append(o)
                seen[key]=replace(base,target_box=b,target_cookies=tuple(objs))
            self.trays_seen=seen
            locked=self.pending is not None or self.phase!="LOCATE"
            key=self.selected_tray if locked else next((k for k in seen if not self.tray_done(k)),None)
            self.scene=seen.get(key)
            self.visual_error=None if self.scene is not None else "Current view does not confirm requested tray"
            return self.scene

        def target_quota(self,key):
            return quotas[int(key[1:])-1] if quotas else len(self.spec["target_slots_local"])

        def active_quota(self):
            return self.target_quota(self.selected_tray)

        def tray_done(self,key):
            return self.tray_verified.get(key,0)>=self.target_quota(key)

        def load_context(self,key):
            self.inventory_view,self.slot_views=self.tray_caches.get(key,(None,{}))

        def store_context(self,key):
            self.tray_caches[key]=(self.inventory_view,self.slot_views)

        def emit(self,event,**kw):
            if event=="variable_release_verified":
                self.tray_verified[self.selected_tray]=kw["total"]
                self.tray_caches.pop(self.selected_tray,None)
                self.decision_views=0
                self.batch_history.append(dict(result="release_verified",tray=self.selected_tray,
                                               added=kw["added"],total=kw["total"]))
            elif event=="variable_held_confirmed":
                self.batch_history.append(dict(result="held_visible",count=kw["count"]))
            return super().emit(event,**kw)

        def choose_pick(self,packet,scene):
            if self.pending is not None:
                try:return super().choose_pick(packet,scene)
                except LocalizationFailure as exc:
                    self.last_policy_error=str(exc)
                    self.batch_history.append(dict(result="refresh_rejected",detail=str(exc)))
                    self.active_box=None;self.pending=None
                    return
            self.decision_turn+=1
            if self.decision_turn>24:
                self.fail("Episode batch decision budget exhausted");return
            self.api.call_limit=48
            goals={};moves=[];descriptions={};source_seen={}
            xs=np.unique(np.asarray(self.spec["target_slots_local"])[:,0])
            robot=packet.pad_midpoint_world
            for o in scene.source_cookies:
                if o.column is not None:source_seen.setdefault(f"S{o.column}",[]).append(float(o.position@scene.source_box.rotation[:,1]))
            src_by_n={n:sources(packet,scene,self.spec,n) for n in range(1,11)};reach={}
            for key,s in sorted(self.trays_seen.items()):
                if self.tray_done(key):continue
                self.load_context(key)
                current=self.planning_inventory(packet,s)
                counts=np.bincount(np.argmin(abs(current[:,:1]-xs),axis=1),minlength=len(xs)) if len(current) else np.zeros(len(xs),int)
                lane_capacity=[int(np.isclose(np.asarray(self.spec["target_slots_local"])[:,0],x).sum()) for x in xs]
                quota=self.target_quota(key)
                descriptions[key]=dict(quota=quota,seen_columns=counts.tolist(),capacity=lane_capacity,
                                       verified=self.tray_verified.get(key,0))
                for n in range(1,min(10,quota-len(current))+1):
                    targets=self.visible_destinations(packet,s,n,current)
                    if not targets:continue
                    for col,(objects,entry) in src_by_n[n].items():
                        for j,(target,empty) in targets.items():
                            if counts[j]+n>lane_capacity[j]:continue
                            g=BatchGoal(j,objects,s.source_box.rotation,target,s.target_box.position,s.target_box.rotation,
                                np.asarray(self.spec["cookie_half_size"]),packet.timestamp,int(col),entry,empty)
                            if (n,col) not in reach:
                                ordinary=self.reachable_pick(g,packet.observation["observation.state"])
                                reach[n,col]=(bool(ordinary or wider_grasp(self,g,packet.observation["observation.state"])),not ordinary)
                            valid,wide=reach[n,col]
                            if not valid:continue
                            src=f"S{col}";dst=f"{key}C{j+1}";action=f"M/{n}/{src}/{dst}"
                            pick=objects.mean(0);place=g.target_position+g.target_rotation@target.mean(0)
                            travel=round(1000*(np.linalg.norm(robot-pick)+np.linalg.norm(pick-place)))
                            goals[action]=(key,g)
                            moves.append(dict(id=action,n=n,src=src,dst=dst,lane_used=int(counts[j]),
                                lane_room=lane_capacity[j]-int(counts[j]),wide=wide,source_evidence=round(entry,3),
                                dest_evidence=round(empty,3),free_evidence=round(min(entry,empty),3),travel_mm=travel))
                self.store_context(key)
            views=(["OS"]+["O"+k for k in sorted(descriptions)]) if self.decision_views<2 else []
            state=dict(turn=self.decision_turn,goal="Fill the target box.",public_quotas=quotas,
                       trays=descriptions,verified_by_tray=self.tray_verified.copy(),
                       seen_source_runs={k:[len(r) for r in np.split(np.sort(v),np.flatnonzero(np.diff(np.sort(v))>.0115)+1)] for k,v in source_seen.items()},
                       transfers=moves,observe=views,observation_budget_left=2-self.decision_views,
                       source_unresolved=not any(src_by_n.values()) or bool(reach) and not any(v[0] for v in reach.values()),
                       last_error=self.last_policy_error,
                       history=self.batch_history[-8:])
            jpeg=camera_board(packet,scene,self.trays_seen,self.spec)
            enhanced,current=self.feedback.decision(self,packet,state) if self.feedback is not None else (state,None)
            try:
                choice=(study.choose(self,packet,state,enhanced,current,jpeg,goals) if study is not None
                        else select(mode,self.api,enhanced,jpeg,out))
            except ValueError as exc:
                self.fail("Invalid or unreadable decision: "+str(exc));return
            if choice is None:
                self.fail("No certified transfer after observation budget");return
            self.batch_history.append(dict(choice=choice,transfer_choices=len(moves)))
            if choice.startswith("O"):
                self.decision_views+=1;self.view_attempt=self.decision_views-1
                self.need_source_view=choice=="OS";self.view_focus="source_entry" if self.need_source_view else "target_empty"
                self.blocked_region=0;self.source_column="auto"
                if choice!="OS":self.scene=self.trays_seen[choice[1:]]
                try:
                    self.start_observation(packet)
                    if self.feedback is not None:self.feedback.commit(choice,current)
                    self.emit("batch_observation_started",choice=choice,turn=self.decision_turn)
                except LocalizationFailure as exc:self.last_policy_error=str(exc)
                return
            key,self.pending=goals[choice];self.selected_tray=key;self.scene=self.trays_seen[key]
            self.active_box=self.scene.target_box;self.load_context(key);self.view_attempt=0
            self.last_policy_error=None
            self.report["selections"].append(dict(source=self.pending.source_column,region=self.pending.index,
                 count=len(self.pending.source_positions),tray=key,at=packet.timestamp))
    module.ImageLoop=DecisionLoop

"""Size-aware Qwen visual selection, encoder control, held-object sensing and release checks."""
import numpy as np
from scipy.optimize import linear_sum_assignment
from a3_batch_skills.rgbd_localization import LocalizationFailure
from a3_continuability import placement_planning
from a3_continuability.batch_vision import LocalizationError, RGBDFrame
from a3_continuability.held_batch_vision import CANONICAL
from a3_continuability.task_completion import FinalVisualSettling
from batch_candidates import destinations, goals_for_count, inventory, measured_internal_gap
from qwen_recovery import wider_grasp
from variable_held import fit_batch, placement_pose


def match_final(current,expected):
    """One observation per retained or added object, in the expected column and height band."""
    if len(current)!=len(expected) or not len(expected):return False
    delta=expected[:,None]-current[None,:]
    xy=np.linalg.norm(delta[:,:,:2],axis=2)
    valid=(xy<=.008)&(abs(delta[:,:,2])<=.004)
    a,b=linear_sum_assignment(np.where(valid,xy,1.))
    return bool(valid[a,b].all())


def install_variable(live,preferred,*,strict=False,selector=None,quotas=None,prefer_existing=False):
    if not 1<=preferred<=10:raise ValueError("Preferred count must be between 1 and 10")
    # The path planner still checks the actual corners of every measured slab.
    placement_planning.placement_goal=placement_pose
    parent=live.ImageLoop
    class Variable(parent):
        def active_quota(self):
            return len(self.spec["target_slots_local"]) if quotas is None else quotas[len(self.finished_bins)]

        def planning_inventory(self,packet,scene):
            current=inventory(scene);box=scene.target_box
            prior=getattr(self,"inventory_view",None)
            if prior is not None:
                t,pos,rot,old=prior
                stationary=(0<=packet.timestamp-t<=12 and np.linalg.norm(pos-box.position)<=.0015
                            and np.linalg.norm(rot-box.rotation)<=.022)
                if stationary and len(current)<len(old):
                    d=np.linalg.norm(current[:,None]-old[None,:],axis=2)
                    a,b=linear_sum_assignment(d)
                    if np.all(d[a,b]<.004):
                        # Positive occupancy can be retained through brief occlusion
                        # before a grasp. Partial views do not reset its age.
                        seen=old.copy();seen[b]=current[a]
                        return seen
                if not stationary or len(current)!=len(old):self.slot_views={}
            self.inventory_view=(packet.timestamp,box.position.copy(),box.rotation.copy(),current.copy())
            return current

        def visible_destinations(self,packet,scene,n,current):
            from improvements import cookie_surface_in_slot
            if not hasattr(self,"slot_views"):self.slot_views={}
            box=scene.target_box;half=np.asarray(self.spec["cookie_half_size"])
            targets=destinations(packet,scene,self.spec,n,current)
            for j,(dest,frac) in targets.items():
                self.slot_views[n,j]=(packet.timestamp,box.position.copy(),box.rotation.copy(),dest.copy(),frac)
            for (count,j),(t,pos,rot,dest,frac) in list(self.slot_views.items()):
                if count!=n or j in targets:continue
                if (not 0<=packet.timestamp-t<=12 or np.linalg.norm(pos-box.position)>.0015
                        or np.linalg.norm(rot-box.rotation)>.022 or packet.pad_midpoint_world[2]<box.rim_z+.02):
                    continue
                lo=dest[:,:2].min(0)-half[:2]+.001
                hi=dest[:,:2].max(0)+half[:2]-.001
                if np.any(np.all((current[:,:2]>=lo)&(current[:,:2]<=hi),axis=1)):continue
                if cookie_surface_in_slot(packet,box,lo,hi,self.spec["floor_offset_m"],2*half[2]):continue
                targets[j]=(dest,frac)
            return targets

        def observe_goal(self,packet,*,verify=False):
            if verify or self.view_focus!="source_entry" or not getattr(self,"need_source_view",False):
                return super().observe_goal(packet,verify=verify)
            # This helper chooses only a camera viewpoint. A fresh floor certificate
            # and a fresh contiguous group are still required before closing.
            from a3_continuability import sensor_batch_loop as base
            original=base.select_visible_five
            def visible_group(scene,*,column):
                groups={}
                for c in scene.source_cookies:
                    if c.column is not None:groups.setdefault(c.column,[]).append(c)
                if not groups:
                    known=getattr(self,"last_source_view_hint",())
                    if known:
                        self.emit("observe_last_worked_column",source_column=known[0].column)
                        return known
                    return original(scene,column=column)
                ordered=sorted(groups,key=lambda col:(-len(groups[col]),col))
                which=ordered[min(self.view_attempt,len(ordered)-1)]
                return sorted(groups[which],key=lambda c:float(c.position@scene.source_box.rotation[:,1]))[:preferred]
            base.select_visible_five=visible_group
            try:return super().observe_goal(packet,verify=verify)
            finally:base.select_visible_five=original

        def choose_pick(self,packet,scene):
            state=packet.observation["observation.state"]
            current=self.planning_inventory(packet,scene)
            capacity=len(self.spec["target_slots_local"])
            quota=self.active_quota()
            if quota>capacity:raise LocalizationFailure("Requested tray quota exceeds its physical capacity")
            room=quota-len(current)
            self.api.call_limit=max(self.api.call_limit,14+3*len(self.completed))
            self.view_focus="source_entry";self.blocked_region=None
            if self.pending is None:
                if room<1:raise LocalizationFailure("No visible remaining tray capacity")
                slots=np.asarray(self.spec["target_slots_local"]);xs=np.unique(slots[:,0])
                occupied=np.argmin(abs(current[:,:1]-xs),axis=1) if len(current) else np.array([],dtype=int)
                rooms=[int(np.isclose(slots[:,0],x).sum()-np.sum(occupied==j)) for j,x in enumerate(xs)]
                # Consider a batch that exactly finishes a started column before
                # opening a new one; if it cannot be picked, other counts remain legal.
                close_first=sorted({r for j,r in enumerate(rooms) if 0<r<=min(preferred,room)
                                    and np.any(occupied==j)})
                sizes=(preferred,) if strict else tuple(dict.fromkeys([*close_first,*range(min(preferred,room),0,-1)]))
                offered={}
                visible_target=False
                evidence={}
                for count in sizes:
                    if count>room:continue
                    targets=self.visible_destinations(packet,scene,count,current)
                    options=goals_for_count(packet,scene,self.spec,count,targets)
                    if targets:visible_target=True
                    # Keep the ordinary grasp if one exists for this count. Expand the wrist
                    # envelope only when all ordinary source columns were rejected.
                    by_column={key[0]:g for key,g in options.items()}
                    reachable={c for c,g in by_column.items() if self.reachable_pick(g,state)}
                    if not reachable:
                        reachable={c for c,g in by_column.items() if wider_grasp(self,g,state)}
                        if reachable and len(current)>0 and not self.completed and self.view_attempt==0:
                            self.view_focus="source_entry";self.source_column="auto";self.need_source_view=True
                            raise LocalizationFailure("Inspect source once for a less tilted grasp before filling a preloaded tray")
                    offered={key:g for key,g in options.items() if key[0] in reachable}
                    evidence[count]={"target_columns":list(targets),"candidate_columns":sorted(by_column),
                                     "reachable_columns":sorted(reachable)}
                    if offered:break
                if not offered:
                    visible_target=visible_target or bool(destinations(packet,scene,self.spec,1))
                    self.view_focus="source_entry" if visible_target else "target_empty"
                    self.need_source_view=visible_target
                    self.source_column="auto"
                    self.blocked_region=0
                    self.emit("variable_candidate_blocked",available=evidence,
                              source_observations=len(scene.source_cookies),retained_count=len(current))
                    raise LocalizationFailure("No visible exposed batch with measured entry, grasp and free destination")
                # Prefer completing a partially filled column over leaving two small gaps.
                remaining={j:int(np.isclose(slots[:,0],xs[j]).sum()-np.sum(occupied==j)-count)
                           for _,j in offered}
                best=min(remaining.values())
                offered={key:g for key,g in offered.items() if remaining[key[1]]==best}
                if selector is not None:
                    key=selector(packet,offered)
                    goal=offered[key];record={"selector":"component_test"}
                else:
                    import cv2
                    from tray_prompt import read_crops
                    ask=self.api.ask
                    def ask_json(stage,prompt,image):
                        try:return ask(stage,prompt,image)
                        except ValueError:
                            # Retry only a malformed visual reply, never a provider quota error.
                            return ask(stage+"_json_retry",prompt+" 请只返回有效的 JSON 对象，不要解释。",image)
                    def request(stage,prompt,image):
                        if stage=="raw_front":
                            frame=packet.rgbd.frames[0]
                            return read_crops(ask_json,cv2.cvtColor(frame.rgb,cv2.COLOR_RGB2BGR),frame,scene,
                                              live.coarse_in_tray,whole_image=True)
                        return ask_json(stage,prompt.replace("五片",f"{count}片").replace("五块",f"{count}块"),image)
                    self.api.ask=request
                    try:goal,record=live.select_from_image(self.api,packet,scene,offered,self.rng)
                    finally:self.api.ask=ask
                self.pending=goal
                self.report["selections"].append(dict(record,source=goal.source_column,region=goal.index,
                    count=len(goal.source_positions),positions=goal.source_positions,at=packet.timestamp))
                if self.active_box is None:self.active_box=scene.target_box
                return
            prev=self.pending
            if packet.timestamp<=prev.timestamp:return
            self.pending=None
            n=len(prev.source_positions)
            if n>room:raise LocalizationFailure("Observed remaining quota changed")
            targets=self.visible_destinations(packet,scene,n,current)
            goal=goals_for_count(packet,scene,self.spec,n,targets).get((prev.source_column,prev.index))
            if goal is None:raise LocalizationFailure("Selected batch is no longer visible or clear")
            if max(np.linalg.norm(a-b) for a,b in zip(live.centers(prev),live.centers(goal)))>.003:
                raise LocalizationFailure("Batch moved during visual decision")
            for rotation,old in ((goal.source_rotation,prev.source_rotation),(goal.target_rotation,prev.target_rotation)):
                if np.arccos(np.clip((np.trace(rotation.T@old)-1)/2,-1,1))>np.deg2rad(3):
                    raise LocalizationFailure("Box rotated during visual decision")
            if not (self.reachable_pick(goal,state) or wider_grasp(self,goal,state)):
                raise LocalizationFailure("Refreshed grasp is outside the robot workspace")
            self.goal=goal;self.prior_positions=current.copy();self.batch_quota=quota
            col_objects=[o for o in scene.source_cookies if o.column==goal.source_column]
            remainder=[o for o in col_objects if np.linalg.norm(goal.source_positions-o.position,axis=1).min()>.004]
            self.last_source_view_hint=tuple(remainder or col_objects)
            self.slot_views.clear();self.inventory_view=None;self.need_source_view=False
            self.approved_views=packet.rgbd
            width=np.ptp(goal.source_positions@goal.source_rotation[:,1])+2*goal.half_size[1]
            self.insert=float(np.clip((width-.0038)/.085,0,1))
            self.opening=1.;self.release_width=None;self.release_expected=None
            self.count_window=FinalVisualSettling()
            self.grasp_count=n
            rot=goal.source_rotation@CANONICAL
            pad=goal.source_positions[[0,-1]].mean(0)+.010*goal.source_rotation[:,2]
            self.pick=(pad-rot@self.motion.pad_offset,rot) if self.pitch is None else self.pitch[:2]
            self.report["executed_goals"].append(dict(source=goal.source_column,region=goal.index,count=n))
            self.transition("APPROACH",(self.pick[0]+[0,0,.082],self.pick[1]))

        def fit_held(self,packet):
            goal=self.goal;n=len(goal.source_positions);state=packet.observation["observation.state"]
            frames=[RGBDFrame(f.rgb,f.depth_m,*packet.calibrations[name],name)
                    for name,f in zip(("front","left_wrist","right_wrist"),packet.rgbd.frames)]
            pos,rot=self.motion.pose(state)
            items=fit_batch(frames,pos,rot,self.motion.pad_offset,goal.half_size,
                            self.scene.source_box.position[2]+self.spec["source_floor_top_offset_m"],n,
                            goal.source_rotation)
            center=goal.target_position+goal.target_rotation@goal.target_positions_box.mean(0)+[0,0,.002]
            kw=dict(emit=lambda **r:self.emit(**r),target_box=self.scene.target_box,
                    half_size=goal.half_size,floor_offset=self.spec["floor_offset_m"])
            xyz=np.array([item.position for item in items])
            ext=np.array([np.abs(item.rotation.T@rot[:,0])@goal.half_size for item in items])
            y=xyz@rot[:,0]
            gap_offset=packet.jaw_gap_m-.085*state[7]
            self.release_width=float(np.clip((max(y+ext)-min(y-ext)+.006-gap_offset)/.085,0,1))
            pose,details=self.plan_release(packet,items,pos,rot,center,kw)
            self.placement_reference_by_phase={k:np.asarray(v) for k,v in details[-1]["endpoint_joints"].items()}
            expected_world=(xyz-pos)@rot@pose.rotation.T+pose.position
            self.release_expected=(expected_world-goal.target_position)@goal.target_rotation
            self.release_expected[:,2]-=.002
            self.emit("variable_held_confirmed",count=n,centers=xyz.tolist(),release_opening=self.release_width)
            self.place=(pose.position,pose.rotation)
            self.transition("TRANSPORT",(pose.position+[0,0,.10],pose.rotation))

        def plan_release(self,packet,items,pos,rot,center,kw):
            from free_transit import plan
            state=packet.observation["observation.state"];goal=self.goal
            args=(self,placement_planning.choose_placement,self.motion,state,items,pos,rot,goal.target_rotation)
            # Extra release clearance matters when already sharing a packed column.
            if not any(abs(p[0]-goal.target_positions_box[0,0])<goal.half_size[0] for p in self.prior_positions):
                return plan(*args,center,**kw)
            from release_clearance import gripper_shapes,margin
            from a3_batch_skills.visual_goals import floor_visibility,rectangle_samples
            shapes=[shape for opening in np.linspace(float(state[7]),self.release_width,3)
                    for shape in gripper_shapes(self.motion,state,opening)]
            bounds=placement_planning.placement_bounds
            def checked(candidate,*context):
                result=bounds(candidate,*context)
                separation=margin(candidate,shapes,kw["target_box"],self.prior_positions,
                                  goal.half_size,kw["floor_offset"])
                return dict(result,safe=result["safe"] and separation>=.00075,release_margin_m=separation)
            placement_planning.placement_bounds=checked
            failure=None
            try:
                for shift in (0.,-.002,.002,-.004,.004,-.006,.006,-.008,.008):
                    if shift:
                        dest=goal.target_positions_box[:,:2]+[0,shift]
                        lo=dest.min(0)-goal.half_size[:2]+.001
                        hi=dest.max(0)+goal.half_size[:2]-.001
                        if floor_visibility(self.approved_views,self.scene.target_box,rectangle_samples(lo,hi),
                                            kw["floor_offset"])<.90:continue
                    try:
                        result=plan(*args,center+goal.target_rotation[:,1]*shift,**kw)
                        self.emit("occupied_column_release_checked",shift_m=shift)
                        return result
                    except LocalizationError as exc:failure=exc
            finally:
                placement_planning.placement_bounds=bounds
            raise LocalizationError("No release sweep clears occupied tray: "+str(failure))

        def _refined_release(self,packet):
            # For a variable group only the certified insertion endpoint authorizes opening.
            return False

        def transition(self,phase,goal=None):
            if phase=="VIEW" and self.phase=="RETREAT":self.opening=max(self.opening,.53)
            return super().transition(phase,goal)

        def act(self,packet,*,fresh=True):
            self.retreat_state=packet.observation["observation.state"]
            if self.phase not in ("PINCH","OPEN","VERIFY"):
                return super().act(packet,fresh=fresh)
            self.steps+=1;self.age+=1
            state=packet.observation["observation.state"]
            if self.phase=="PINCH":
                n=self.grasp_count;thickness=2*self.goal.half_size[1]
                minimum=max(0.,.24+(n-5)*thickness/.085)
                self.grip=max(minimum,self.grip-.004)
                compact=packet.jaw_gap_m is not None and abs(packet.jaw_gap_m-n*thickness)<.005
                resisted=state[7]-self.grip>(.010 if n<=2 else .025)
                self.pinch_stable=self.pinch_stable+1 if compact and resisted else 0
                action,_=self.motion.command(state,*self.pick,self.grip,speed=.0008)
                if self.pinch_stable>=3:
                    p,r=self.motion.pose(state)
                    self.transition("LIFT",(p+[0,0,.14],r))
                elif self.age>=150:self.fail("No stable compact grip for requested batch")
                return action
            if self.phase=="OPEN":
                self.opening=min(self.release_width,self.opening+.01)
                action,_=self.motion.command(state,*self.place,self.opening,speed=.0008)
                if self.age>=25 and self.opening>=self.release_width and state[7]>=self.release_width-.02:
                    p,r=self.motion.pose(state);self.transition("RETREAT",(p+[0,0,.13],r))
                elif self.age>=100:self.fail("Gripper did not release to measured batch width")
                return action
            if fresh:
                scene=self.scene_from(packet)
                now=None if scene is None else inventory(scene)
                expected=np.vstack((self.prior_positions,self.release_expected))
                match=(scene is not None and packet.pad_midpoint_world[2]>scene.target_box.rim_z+.02
                       and match_final(now,expected))
                if self.count_window.update(state,packet.timestamp,now,complete=match,jaw_gap=packet.jaw_gap_m):
                    self.completed.append(self.goal)
                    self.emit("variable_release_verified",added=self.grasp_count,total=len(now))
                    self.source_column=self.goal.source_column
                    self.goal=self.pending=None;self.view_attempt=0;self.blocked_region=None;self.view_focus="source_entry"
                    if len(now)>self.batch_quota:
                        self.fail("Observed count exceeds active tray quota")
                    elif len(now)==self.batch_quota:
                        self.emit("tray_quota_verified",tray=len(self.finished_bins)+1,observed=len(now),
                                  quota=self.batch_quota,center=scene.target_box.position.tolist())
                        if quotas is None or len(self.finished_bins)+1>=len(quotas):
                            self.transition("DONE")
                        else:
                            self.finished_bins.append(self.active_box)
                            self.finished_goals=list(self.completed)
                            self.active_box=None;self.source_column="auto";self.scene=None;self.clear_views.clear()
                            self.slot_views.clear();self.inventory_view=None;self.need_source_view=False
                            self.last_source_view_hint=();self.approved_views=None
                            self.transition("LOCATE")
                    else:self.transition("LOCATE")
            if self.phase=="VERIFY" and self.age>=60:
                if self.view_attempt>=3 or self.scene is None:self.fail("Variable release count or retained objects unconfirmed")
                else:
                    self.view_attempt+=1;self.count_window=FinalVisualSettling()
                    try:self.start_observation(packet,verify=True)
                    except LocalizationFailure as exc:self.fail(str(exc))
            return self.motion.hold(self.opening)
    if not prefer_existing:
        live.ImageLoop=Variable
        return
    class AdaptiveCount(Variable):
        """Preserve a feasible five-piece skill; switch at a measured planning boundary."""
        variable_active=False

        def choose_pick(self,packet,scene):
            if self.variable_active:return Variable.choose_pick(self,packet,scene)
            if self.pending is None and not self.completed and (scene.target_cookies or quotas is not None):
                reason="prefilled_or_explicit_quota"
            elif self.pending is None and not self.completed and measured_internal_gap(packet,scene,self.spec):
                reason="observed_internal_gap_between_source_runs"
            else:
                try:return parent.choose_pick(self,packet,scene)
                except LocalizationFailure as exc:
                    if self.pending is not None or self.view_attempt<3:raise
                    reason=str(exc)
            self.variable_active=True
            self.view_attempt=0;self.source_column="auto";self.pending=None
            self.emit("adaptive_count_enabled",reason=reason)
            return Variable.choose_pick(self,packet,scene)

        def act(self,packet,*,fresh=True):
            method=Variable.act if self.variable_active else parent.act
            return method(self,packet,fresh=fresh)

        def fit_held(self,packet):
            return (Variable.fit_held if self.variable_active else parent.fit_held)(self,packet)

        def transition(self,phase,goal=None):
            return (Variable.transition if self.variable_active else parent.transition)(self,phase,goal)

        def _refined_release(self,packet):
            return (Variable._refined_release if self.variable_active else parent._refined_release)(self,packet)
    live.ImageLoop=AdaptiveCount

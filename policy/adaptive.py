"""Sensor-only alternatives for the isolated failure modes."""
import numpy as np
from a3_batch_skills.rgbd_localization import LocalizationFailure, select_visible_five
from a3_batch_skills.visual_goals import VisualBatchGoal, make_visual_goal, floor_visibility, rectangle_samples
from a3_continuability.held_batch_vision import CANONICAL
from visual_targets import regions
from grasp_geometry import corrected


def install(live, mode):
    grasp = mode.startswith('aligned')
    integrated = mode=='release_grid'
    geometry_enabled = grasp or integrated
    proof_enabled = mode.startswith('aligned_proof') or integrated
    class Adaptive(live.ImageLoop):
        def __init__(self,*args,**kwargs):
            super().__init__(*args,**kwargs)
            self.clear_views={}
            self.pitch=None
            self.observed_lean=0.
            if mode in ('aligned','aligned_proof'):
                self.max_batches=1

        def get_goal(self,packet,scene,index,column):
            if grasp:
                return make_visual_goal(packet.rgbd,scene,self.spec,index,column=column)
            target=regions(self.spec)[index]
            half=np.asarray(self.spec['cookie_half_size'])
            lo=target[:,:2].min(0)-half[:2]+.001
            hi=target[:,:2].max(0)+half[:2]-.001
            box=scene.target_box
            coverage=floor_visibility(packet.rgbd,box,rectangle_samples(lo,hi),self.spec['floor_offset_m'])
            key=(len(self.completed),index)
            local=(np.asarray([c.position for c in scene.target_cookies]).reshape(-1,3)-box.position)@box.rotation
            if np.any(np.all((local[:,:2]>=lo)&(local[:,:2]<=hi),axis=1)):
                self.clear_views.pop(key,None)
                raise LocalizationFailure('Observed occupied destination')
            if coverage>=.90:
                self.clear_views[key]=(packet.timestamp,box.position.copy(),box.rotation.copy(),coverage)
                return make_visual_goal(packet.rgbd,scene,self.spec,index,column=column)
            stored=self.clear_views.get(key)
            if stored is None or coverage<.65:
                raise LocalizationFailure('Target region is occupied or not visibly empty')
            ts,pos,rot,seen=stored
            if not 0<=packet.timestamp-ts<=12 or np.linalg.norm(box.position-pos)>.0015 or np.linalg.norm(box.rotation-rot)>.022:
                raise LocalizationFailure('Destination observation expired or rim moved')
            five=select_visible_five(scene,column=column)
            xyz=np.array([c.position for c in five])
            src=scene.source_box
            pts=(xyz-src.position)@src.rotation
            near=[pts[:,0].mean()-.018,-src.inner_half_size[1]+.001]
            far=[pts[:,0].mean()+.018,pts[:,1].min()-half[1]-.0007]
            if far[1]<=near[1]:
                raise LocalizationFailure('Source entry geometry unresolved')
            clear=floor_visibility(packet.rgbd,src,rectangle_samples(near,far),self.spec['source_floor_top_offset_m'])
            if clear<.9:
                raise LocalizationFailure('No five-cookie end has a visibly clear approach')
            goal=VisualBatchGoal(index,xyz,src.rotation,target,box.position,box.rotation,half,
                                 packet.timestamp,column,clear,seen)
            return goal

        def _make_goal(self,packet,scene,index,column):
            if self.approved!=(column,index):
                raise LocalizationFailure('Not the currently approved visual target')
            return self.metric_goal(packet,scene,self.get_goal(packet,scene,index,column))

        def metric_goal(self,packet,scene,goal):
            if geometry_enabled and self.approved is not None:
                return self.tilt_goal(packet,scene,goal)
            return super().metric_goal(packet,scene,goal)

        def tilt_goal(self,packet,scene,goal):
            try:
                adjusted,dx,deg=corrected(packet,scene,self.spec,goal,tilt=True)
            except LocalizationFailure:
                from grasp_geometry import measure_lean
                deg,_=measure_lean(packet,scene,self.spec,goal)
                if abs(deg)>2.5:
                    raise
                adjusted,dx=goal,None
            self.observed_lean=deg
            self.report.setdefault('grasp_geometry',[]).append(dict(dx=dx,deg=deg))
            return adjusted if deg else goal

        def reachable_pick(self,goal,state):
            self.pitch=None
            if super().reachable_pick(goal,state):
                return True
            if grasp:
                return False
            mid=goal.source_positions[[0,-1]].mean(0)+.010*goal.source_rotation[:,2]
            for degrees in (4,-4,8,-8,12,-12):
                a=np.deg2rad(degrees)
                pitch=np.array([[np.cos(a),0,np.sin(a)],[0,1,0],[-np.sin(a),0,np.cos(a)]])
                rot=goal.source_rotation@pitch@CANONICAL
                pos=mid-rot@self.motion.pad_offset
                if all(pe<=.0025 and re<=.065 for pe,re in
                       (self.motion.pose_error(state,x,rot) for x in (pos+[0,0,.082],pos))):
                    self.pitch=(pos,rot,degrees)
                    return True
            return False

        def choose_pick(self,packet,scene):
            old_scope=self.source_column
            was_pending=self.pending is not None
            if was_pending:
                self.source_column=self.pending.source_column
            original=live.proposals
            def options(packet,scene,spec,completed,source_column,reachable,allowed,refine):
                if grasp:
                    return original(packet,scene,spec,completed,source_column,reachable,allowed,refine)
                cols=sorted({c.column for c in scene.source_cookies if c.column is not None})
                scopes=[cols] if source_column=='auto' else [[source_column],[c for c in cols if c!=source_column]]
                done={g.index for g in completed}
                errors=set()
                for scope in scopes:
                    goals={}
                    for i in range(len(regions(spec))):
                        if i in done or (allowed and i not in allowed):
                            continue
                        for col in scope:
                            try:
                                g=refine(self.get_goal(packet,scene,i,col))
                                if reachable(g):
                                    goals[col,i]=g
                                else:
                                    errors.add('Observed group outside grasp IK tolerance')
                            except LocalizationFailure as err:
                                errors.add(str(err))
                    if goals:
                        return goals,sorted(errors)
                return {},sorted(errors)
            # Each simulator process owns one policy and performs one synchronous inference.
            live.proposals=options
            try:
                super().choose_pick(packet,scene)
                if geometry_enabled and not was_pending and self.pending is not None:
                    self.pending=self.tilt_goal(packet,scene,self.pending)
            except LocalizationFailure:
                self.source_column=old_scope
                self.pending=None
                raise
            finally:
                live.proposals=original
            if not was_pending or self.phase!='APPROACH':
                return
            if self.pitch is not None:
                pos,rot,deg=self.pitch
                self.pick=(pos,rot)
                self.move_goal=(pos+[0,0,.082],rot)
                self.emit('reachable_wrist_pitch',degrees=deg)
            if geometry_enabled and abs(self.observed_lean)>2.5:
                pos,rot=self.pick
                pre=pos+.082*self.goal.source_rotation[:,2]
                pe,re=self.motion.pose_error(packet.observation['observation.state'],pre,rot)
                if pe<=.0025 and re<=.065:
                    self.move_goal=(pre,rot)
            self.clear_views.clear()

        def act(self,packet,*,fresh=True):
            if geometry_enabled and abs(self.observed_lean)>2.5 and self.phase=='PINCH':
                state=packet.observation['observation.state']
                self.steps+=1
                self.age+=1
                close_width=10*self.spec['cookie_half_size'][1]
                supported=state[7]-self.grip>.025
                allowance=.0025 if proof_enabled else .00065
                compact=packet.jaw_gap_m is not None and packet.jaw_gap_m<=close_width+allowance
                self.pinch_stable=self.pinch_stable+1 if supported and compact else 0
                if self.pinch_stable>=3:
                    pos,rot=self.motion.pose(state)
                    self.transition('LIFT',(pos+[0,0,.14],rot))
                    self.emit('compact_grip',gap_m=packet.jaw_gap_m,command=self.grip)
                elif self.age>=65:
                    self.fail('Tilted stack never reached supported five-piece width')
                elif not compact or not supported:
                    if state[7]-self.grip<.065:
                        self.grip=max(.24,self.grip-.003)
                return self.motion.command(state,*self.pick,self.grip,speed=.0008)[0]
            if proof_enabled and abs(self.observed_lean)>2.5 and self.phase=='LIFT':
                state=packet.observation['observation.state']
                self.steps+=1
                self.age+=1
                pos,rot=self.motion.pose(state)
                height=pos[2]-self.pick[0][2]
                if state[7]-self.grip<.040:
                    self.grip=max(.24,self.grip-.003)
                action,reached=self.motion.command(state,*self.move_goal,self.grip,
                                                   speed=.00055 if height<.022 else .0014)
                if reached:
                    self.transition('HELD')
                elif self.age>320:
                    self.fail('Measured lift did not reach its waypoint')
                return action
            return super().act(packet,fresh=fresh)

        def fit_held(self,packet):
            if mode not in ('aligned_proof_full','release_grid') or abs(self.observed_lean)<=2.5:
                return super().fit_held(packet)
            from a3_continuability import placement_planning as planning
            original=planning.choose_placement
            def floor_supported(motion,state,estimates,tool_position,tool_rotation,box_rotation,
                                center_world,**kw):
                upright=planning.placement_candidates(estimates,tool_position,tool_rotation,
                                                      box_rotation,center_world)[0]
                bounds=planning.placement_bounds(upright,upright,estimates,tool_position,tool_rotation,
                                                 kw['target_box'],kw['half_size'],kw['floor_offset'])
                clearance=bounds['min_floor_clearance_m']
                if -.0025<=clearance<-.00025:
                    delta=.0002-clearance
                    center_world=center_world+box_rotation[:,2]*delta
                    self.emit('measured_bottom_clearance',adjustment_m=delta,original_m=clearance)
                return original(motion,state,estimates,tool_position,tool_rotation,box_rotation,
                                center_world,**kw)
            planning.choose_placement=floor_supported
            try:
                return super().fit_held(packet)
            finally:
                planning.choose_placement=original
    if mode in ('multi','release_grid'):
        from multibox import bin_controller
        live.ImageLoop=bin_controller(Adaptive)
    else:
        live.ImageLoop=Adaptive

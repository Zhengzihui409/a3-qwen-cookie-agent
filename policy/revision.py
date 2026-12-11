"""Optional A3 sensor-policy corrections. No simulator state is used here."""
from a3_batch_skills.rgbd_localization import LocalizationFailure

def enable(live,mode):
    baseline=live.ImageLoop
    if mode in ('adaptive','aligned','aligned_full','aligned_proof','aligned_proof_full','adaptive_grid','multi','release_grid'):
        from adaptive import install
        install(live,mode)
        return
    if mode in ('squeeze','dwell','center','lean','lean2','lean_deep','lean_deep_full','lean_full','center_full'):
        class Single(baseline):
            def __init__(self,*a,**kw):
                super().__init__(*a,**kw)
                if not mode.endswith('_full'):
                    self.max_batches=1
                self.hold_before_lift=0
            def adjust(self,packet,scene,g):
                from grasp_geometry import corrected
                result,dx,deg=corrected(packet,scene,self.spec,g,tilt=mode.startswith('lean'))
                self.report.setdefault('grasp_geometry',[]).append(dict(at=packet.timestamp,dx=dx,deg=deg))
                return result
            def metric_goal(self,packet,scene,g):
                if mode.startswith(('center','lean')) and self.approved is not None:
                    return self.adjust(packet,scene,g)
                return super().metric_goal(packet,scene,g)
            def choose_pick(self,packet,scene):
                awaiting=self.pending is None
                super().choose_pick(packet,scene)
                if mode.startswith(('center','lean')) and awaiting and self.pending is not None:
                    try:
                        self.pending=self.adjust(packet,scene,self.pending)
                    except LocalizationFailure:
                        self.pending=None
                        raise
                if mode.startswith('lean_deep') and self.phase=='APPROACH' and self.goal is not None and abs(self.report['grasp_geometry'][-1]['deg'])>=2.5:
                    import numpy as np
                    pos,rot=self.pick
                    low=pos-.005*self.goal.source_rotation[:,2]
                    pre=low+np.array([0.,0.,.082])
                    for target in (pre,low):
                        pe,re=self.motion.pose_error(packet.observation['observation.state'],target,rot)
                        if pe>.0025 or re>.065:
                            self.fail('Tilt grasp outside IK tolerance')
                            return
                    self.pick=(low,rot)
                    self.move_goal=(pre,rot)
            def act(self,packet,*,fresh=True):
                if self.hold_before_lift:
                    self.hold_before_lift-=1
                    return self.motion.command(packet.observation['observation.state'],*self.pick,self.grip,speed=.0008)[0]
                before=self.phase
                a=super().act(packet,fresh=fresh)
                if before=='PINCH' and self.phase=='LIFT' and mode in ('dwell','squeeze'):
                    self.hold_before_lift=8
                    if mode=='squeeze':
                        self.grip=max(.24,self.grip-.025)
                return a
        live.ImageLoop=Single
        return
    if mode in ('alternate','refined_ik','candidate'):
        original=live.proposals
        def candidates(packet,scene,spec,completed,source_column,reachable,remaining,refine=None):
            goals,errors=original(packet,scene,spec,completed,source_column,reachable,remaining,refine)
            if goals or source_column=='auto' or mode=='refined_ik':
                return goals,errors
            return original(packet,scene,spec,completed,'auto',reachable,remaining,refine)
        live.proposals=candidates
        class Switch(baseline):
            def reachable_pick(self,goal,state):
                if super().reachable_pick(goal,state):
                    return True
                if mode=='alternate':
                    return False
                import numpy as np
                from a3_continuability.held_batch_vision import CANONICAL
                rot=goal.source_rotation@CANONICAL
                pick=(goal.source_positions[0]+goal.source_positions[-1])/2+goal.source_rotation[:,2]*.010-rot@self.motion.pad_offset
                seed=state[:7].copy()
                errors=[]
                for target in (pick+[0,0,.082],pick):
                    for _ in range(12):
                        seed,xyz,att=self.motion.placement_ik(target,rot,seed)
                        dp=float(np.linalg.norm(xyz-target))
                        dr=float(np.linalg.norm(att-rot))
                        if dp<=.0025 and dr<=.065:
                            break
                    else:
                        self.motion.pose(state)
                        return False
                    errors.append((dp,dr))
                self.motion.pose(state)
                self.emit('pick_ik_refined',source_column=goal.source_column,pose_errors=errors)
                return True
            def choose_pick(self,packet,scene):
                if self.pending is None or self.pending.source_column==self.source_column:
                    return super().choose_pick(packet,scene)
                previous=self.source_column
                self.source_column=self.pending.source_column
                try:
                    return super().choose_pick(packet,scene)
                except LocalizationFailure:
                    self.source_column=previous
                    raise
        live.ImageLoop=Switch
        return
    raise ValueError(mode)

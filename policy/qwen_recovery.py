"""Certified post-release clearance and wider wrist pitches for a single target as well."""
import numpy as np
from a3_batch_skills.rgbd_localization import LocalizationFailure
from a3_continuability.sensor_batch_loop import EncoderMotion
from inner_pick import pad_clearance
from servo_preview import preview


def retreat_waypoint(motion,state,requested,orientation,opening,rim_z):
    for drop in (0.,.02,.04,.06):
        point=np.asarray(requested)-[0.,0.,drop]
        # Pad-center height less a conservative bound on pad extent.
        if point[2]+(orientation@motion.pad_offset)[2]-.025 < rim_z+.020:
            continue
        shadow=EncoderMotion(motion.model,motion.config,np.r_[state[:8],motion.right])
        shadow.last=motion.last.copy()
        shadow.precision=motion.precision
        shadow.reference_q=None if motion.reference_q is None else motion.reference_q.copy()
        q=np.array(state[:8],copy=True)
        for _ in range(260):
            nxt,reached=shadow.command(q,point,orientation,opening,speed=.004)
            if reached:return point,drop
            if np.max(np.abs(nxt[:7]-q[:7]))<1e-7:break
            q=nxt
    return None,None


def wider_grasp(loop,goal,state):
    if loop.scene is None:return False
    width=np.ptp(goal.source_positions@goal.source_rotation[:,1])+2*goal.half_size[1]
    opening=float(np.clip((width-.0038)/.085,0,1))
    for degrees in (-16,16,-20,20,-24,24,-28,28):
        pose,trace=preview(loop.motion,state,goal,degrees,opening)
        if pose is None:continue
        clear=pad_clearance(loop.motion,state,opening,pose,goal,loop.scene.source_box,
                            loop.spec["source_floor_top_offset_m"])
        if min(clear.values())<.001:continue
        loop.pitch=(*pose,degrees)
        loop.emit("single_tray_grasp_preview",degrees=degrees,source_column=goal.source_column,
                  clearance_m=clear,pad_error_mm=trace[-1]["pad_error_mm"])
        return True
    return False


def install(module):
    parent=module.ImageLoop
    class Recovery(parent):
        def get_goal(self,packet,scene,index,column):
            try:
                return super().get_goal(packet,scene,index,column)
            except LocalizationFailure as exc:
                if "five-cookie" not in str(exc).lower():raise
                original=exc
            # The old five-piece route checks the floor from the front wall even when
            # the exposed run is at the back. Recheck the other end in the actual RGB-D.
            from batch_candidates import sources
            from a3_batch_skills.visual_goals import VisualBatchGoal,floor_visibility,rectangle_samples
            from visual_targets import regions
            candidates=sources(packet,scene,self.spec,5)
            if column not in candidates:raise original
            xyz,entry=candidates[column]
            dest=regions(self.spec)[index];half=np.asarray(self.spec["cookie_half_size"])
            box=scene.target_box
            seen=np.asarray([c.position for c in scene.target_cookies]).reshape(-1,3)
            local=(seen-box.position)@box.rotation
            lo=dest[:,:2].min(0)-half[:2]+.001;hi=dest[:,:2].max(0)+half[:2]-.001
            if np.any(np.all((local[:,:2]>=lo)&(local[:,:2]<=hi),axis=1)):raise original
            empty=floor_visibility(packet.rgbd,box,rectangle_samples(lo,hi),self.spec["floor_offset_m"])
            if empty<.9:raise original
            self.emit("measured_exposed_run",source_column=int(column),entry_fraction=entry)
            return VisualBatchGoal(index,xyz,scene.source_box.rotation,dest,box.position,box.rotation,half,
                                   packet.timestamp,column,entry,empty)

        def act(self,packet,*,fresh=True):
            self.retreat_state=packet.observation["observation.state"]
            return super().act(packet,fresh=fresh)

        def transition(self,phase,goal=None):
            if phase=="TRANSPORT" and getattr(self,"transit_height",None) is not None:
                goal=(self.place[0]+[0,0,self.transit_height],self.place[1])
                self.transit_height=None
            if phase=="RETREAT" and self.phase=="OPEN" and self.scene is not None:
                p,drop=retreat_waypoint(self.motion,self.retreat_state,*goal,self.opening,self.scene.target_box.rim_z)
                if p is not None:
                    goal=(p,goal[1])
                    self.emit("retreat_preview",reduction_mm=1000*drop)
            return super().transition(phase,goal)

        def reachable_pick(self,goal,state):
            if super().reachable_pick(goal,state):return True
            return getattr(self,"single_wide",False) and wider_grasp(self,goal,state)

        def choose_pick(self,packet,scene):
            self.single_wide=self.pending is not None and len(self.finished_bins)<2
            try:
                return super().choose_pick(packet,scene)
            except LocalizationFailure as exc:
                if self.single_wide or len(self.finished_bins)>=2 or "Observed group outside grasp IK tolerance" not in str(exc):
                    raise
                self.single_wide=True
                return super().choose_pick(packet,scene)
            finally:self.single_wide=False
    module.ImageLoop=Recovery

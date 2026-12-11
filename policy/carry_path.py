"""Plan an alternate free-space carry from measured encoders and held object fits."""
import itertools
import numpy as np


def alternate(motion,state,estimates,tool_position,tool_rotation,box_rotation,center_world,
              *,target_box,half_size,floor_offset,source_rim,emit=None):
    from a3_continuability import placement_planning as planner
    from a3_continuability.batch_vision import LocalizationError
    candidates = planner.placement_candidates(estimates,tool_position,tool_rotation,box_rotation,center_world,
                                              include_tilt=True)
    corners = np.array(list(itertools.product((-1,1),repeat=3)))*np.asarray(half_size)
    points = np.vstack([obj.position+corners@obj.rotation.T for obj in estimates])
    held = (points-tool_position)@tool_rotation
    floor = max(source_rim,target_box.rim_z)+.025
    failures = []
    try:
        for candidate in candidates:
            safe = planner.placement_bounds(candidate,candidates[0],estimates,tool_position,tool_rotation,
                                            target_box,half_size,floor_offset)
            if not safe["safe"]:
                continue
            high = candidate.position+[0,0,.10]
            q0 = np.asarray(state[:7],float); q = q0.copy()
            for _ in range(32):
                q,pos,rot = motion.placement_ik(high,candidate.rotation,q)
                pe = np.linalg.norm(pos-high)
                re = np.arccos(np.clip((np.trace(rot.T@candidate.rotation)-1)/2,-1,1))
                if pe < .0006 and re < .01:
                    break
            else:
                failures.append("high_waypoint");continue
            if np.max(abs(q-q0)) > np.pi:
                failures.append("joint_travel");continue
            end = np.r_[q,state[7]]
            lower = planner.check_placement_chain(motion,end,candidate)
            if not lower["feasible"]:
                failures.append("insertion");continue
            min_height = np.inf
            samples = max(2,int(np.ceil(np.max(abs(q-q0))/.01))+1)
            for fraction in np.linspace(0.,1.,samples):
                pos,rot = motion.pose(np.r_[q0+fraction*(q-q0),state[7]])
                min_height = min(min_height,float((held@rot.T+pos)[:,2].min()),float(pos[2]))
            if min_height < floor:
                failures.append("carry_clearance");continue
            details = dict(**lower,geometry=safe,carry_samples=samples,carry_clearance_m=min_height-floor+.025,
                           yaw_radians=candidate.yaw_radians,tilt_radians=candidate.tilt_radians)
            if emit:
                emit(event="verified_joint_carry",**details)
            return candidate,[details],q
    finally:
        motion.pose(state)
    raise LocalizationError("No measured high-clearance joint transit: "+",".join(failures))


def install(module):
    from a3_continuability import placement_planning as planner
    from a3_continuability.batch_vision import LocalizationError
    parent = module.ImageLoop
    class Carry(parent):
        def fit_held(self,packet):
            try:
                return super().fit_held(packet)
            except LocalizationError as exc:
                if len(self.finished_bins) < 2 or str(exc)!="No upright placement candidate has a bounded reachable full path":
                    raise
            original = planner.choose_placement
            def choose(*args,**kwargs):
                selected,diagnostics,q = alternate(*args,**kwargs,source_rim=self.scene.source_box.rim_z)
                self.carry_joint_goal = q
                self.carry_joint_start = np.array(packet.observation["observation.state"][:7],dtype=float)
                self.carry_fraction = 0.
                return selected,diagnostics
            planner.choose_placement = choose
            try:
                return super().fit_held(packet)
            finally:
                planner.choose_placement = original

        def act(self,packet,*,fresh=True):
            if self.phase!="TRANSPORT" or getattr(self,"carry_joint_goal",None) is None:
                return super().act(packet,fresh=fresh)
            self.steps+=1
            self.age+=1
            state=packet.observation["observation.state"]
            q0,q1=self.carry_joint_start,self.carry_joint_goal
            # Advance along the checked joint path only while encoders track the command.
            if np.max(abs(state[:7]-self.motion.last[:7]))<.035:
                length=max(.001,float(np.max(abs(q1-q0))))
                self.carry_fraction=min(1.,self.carry_fraction+.012/length)
            cmd=q0+self.carry_fraction*(q1-q0)
            self.motion.last=np.r_[cmd,self.grip]
            if self.carry_fraction==1. and np.max(abs(q1-state[:7]))<.012:
                pe,re=self.motion.errors(state,*self.move_goal)
                if pe<.0025 and re<.045:
                    self.carry_joint_goal=None
                    self.transition("PREINSERT",(self.place[0]+[0,0,.035],self.place[1]))
            if self.age>260:
                self.fail("Measured transport did not track its checked carry path")
            return self.motion.last.copy()
    module.ImageLoop=Carry

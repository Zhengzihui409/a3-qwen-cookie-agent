"""Verify execution of a high transit waypoint in addition to waypoint-chain IK."""
from itertools import product
import numpy as np
from a3_continuability.batch_vision import LocalizationError
from a3_continuability.sensor_batch_loop import EncoderMotion
from carry_path import alternate


def servo_reaches(motion,state,point,rot,opening):
    shadow=EncoderMotion(motion.model,motion.config,np.r_[state[:8],motion.right])
    shadow.last=motion.last.copy();shadow.precision=motion.precision
    q=np.asarray(state[:8]).copy()
    for _ in range(260):
        nxt,ok=shadow.command(q,point,rot,opening,speed=.004)
        if ok:return True
        if np.max(abs(nxt[:7]-q[:7]))<1e-7:return False
        q=nxt
    return False


def lower_chain(motion,q,high,candidate):
    from a3_continuability.placement_planning import sample_segment
    joints={"TRANSPORT":q.tolist()};worst_pos=worst_angle=0.;samples=0
    for phase,z in (("PREINSERT",.035),("INSERT",0.)):
        end=candidate.position+[0,0,z]
        for point,rotation in sample_segment(high,candidate.rotation,end,candidate.rotation):
            q,pos,r=motion.placement_ik(point,rotation,q)
            dp=np.linalg.norm(pos-point);dr=np.arccos(np.clip((np.trace(r.T@rotation)-1)/2,-1,1))
            if not np.isfinite(q).all() or dp>.0015 or dr>.025:return None
            worst_pos=max(worst_pos,dp);worst_angle=max(worst_angle,dr);samples+=1
        joints[phase]=q.tolist();high=end
    return dict(feasible=True,endpoint_joints=joints,checked_samples=samples,
                max_position_error_m=float(worst_pos),max_rotation_error_rad=float(worst_angle))


def multistart(loop,motion,state,items,pos,rot,box_rot,center,*,target_box,half_size,floor_offset,emit=None):
    from a3_continuability.placement_planning import placement_candidates,placement_bounds
    poses=placement_candidates(items,pos,rot,box_rot,center,include_tilt=True)
    corners=np.array(list(product((-1,1),repeat=3)))*half_size
    held=(np.vstack([o.position+corners@o.rotation.T for o in items])-pos)@rot
    rim=max(loop.scene.source_box.rim_z,target_box.rim_z);start=np.asarray(state[:7])
    middle=motion.ik._ranges[0].mean(axis=1)
    reasons=set()
    try:
        for candidate in poses:
            bounds=placement_bounds(candidate,poses[0],items,pos,rot,target_box,half_size,floor_offset)
            if not bounds["safe"]:reasons.add("slab_geometry");continue
            for height in (.10,.085,.07):
                high=candidate.position+[0,0,height]
                for seed in (start,(start+middle)/2,middle):
                    q=seed.copy()
                    for _ in range(35):
                        next_q,point,r=motion.placement_ik(high,candidate.rotation,q)
                        dp=np.linalg.norm(point-high)
                        dr=np.arccos(np.clip((np.trace(r.T@candidate.rotation)-1)/2,-1,1))
                        stagnant=np.max(abs(q-next_q))<1e-6
                        q=next_q
                        if (dp<=.0015 and dr<=.025) or stagnant:break
                    if dp>.0015 or dr>.025 or np.max(abs(q-start))>3.0:
                        reasons.add("high_waypoint");continue
                    tail=lower_chain(motion,q.copy(),high,candidate)
                    if tail is None:reasons.add("insertion_chain");continue
                    clearance=np.inf
                    for s in np.linspace(0,1,max(2,int(np.ceil(max(abs(q-start))/.01))+1)):
                        at,r=motion.pose(np.r_[start+s*(q-start),state[7]])
                        clearance=min(clearance,float((held@r.T+at)[:,2].min()),float(at[2]))
                    if clearance-rim<.025:reasons.add("carry_clearance");continue
                    tail.update(geometry=bounds,carry_clearance_m=clearance-rim,height_m=height)
                    if emit:emit(event="alternate_joint_route",height_m=height,clearance_m=clearance-rim,
                                 yaw=candidate.yaw_radians,tilt=candidate.tilt_radians)
                    loop.transit_height=height
                    return candidate,[tail],q
    finally:motion.pose(state)
    raise LocalizationError("No bounded joint route through high waypoint: "+",".join(sorted(reasons)))


def plan(loop,original,motion,state,items,pos,rot,box_rot,center,**options):
    from a3_continuability.placement_planning import placement_candidates,placement_bounds
    upright=placement_candidates(items,pos,rot,box_rot,center)[0]
    bounds=placement_bounds(upright,upright,items,pos,rot,options["target_box"],
                            options["half_size"],options["floor_offset"])
    floor=bounds["min_floor_clearance_m"]
    if -.0025<=floor<-.00025 and bounds["wall_margin_m"]>=.0005:
        # Use the observed lowest corner, matching the archived floor-supported planner.
        # The full geometric and kinematic tests are rerun at the corrected height.
        center=np.asarray(center)+(.0002-floor)*np.asarray(box_rot)[:,2]
        loop.emit("measured_floor_alignment",prior_clearance_m=floor,raised_m=.0002-floor)
    args=(motion,state,items,pos,rot,box_rot,center)
    def use_joint_path(q):
        loop.carry_joint_start=np.array(state[:7],copy=True)
        loop.carry_joint_goal=np.array(q,copy=True);loop.carry_fraction=0.
    def fallback():
        try:return alternate(*args,**options,source_rim=loop.scene.source_box.rim_z)
        except LocalizationError:
            try:return multistart(loop,*args,**options)
            except LocalizationError:
                loop.failed_carry_sample=dict(state=np.array(state),right=motion.right,config=motion.config,
                    items=items,tool_position=pos,tool_rotation=rot,box_rotation=box_rot,center=center,
                    source_rim=loop.scene.source_box.rim_z,
                    bounds={k:v for k,v in options.items() if k!="emit"})
                raise
    try:pose,reports=original(*args,**options)
    except LocalizationError:
        pose,reports,q=fallback()
        use_joint_path(q)
        return pose,reports
    high=pose.position+[0,0,.10]
    if servo_reaches(motion,state,high,pose.rotation,loop.grip):return pose,reports
    q=np.asarray(reports[-1]["endpoint_joints"]["TRANSPORT"])
    q0=np.asarray(state[:7])
    corner=np.asarray(list(product((-1,1),repeat=3)))*options["half_size"]
    held=(np.vstack([item.position+corner@item.rotation.T for item in items])-pos)@rot
    clearance=np.inf
    try:
        for s in np.linspace(0,1,max(2,int(np.ceil(max(abs(q-q0))/.01))+1)):
            at,r=motion.pose(np.r_[q0+s*(q-q0),state[7]])
            clearance=min(clearance,at[2],float((held@r.T+at)[:,2].min()))
        clearance-=max(loop.scene.source_box.rim_z,options["target_box"].rim_z)
        pe,re=motion.errors(np.r_[q,state[7]],high,pose.rotation)
    finally:motion.pose(state)
    if clearance>=.025 and max(abs(q-q0))<=np.pi and pe<=.0015 and re<=.025:
        use_joint_path(q)
        loop.emit("checked_joint_transit_after_servo_stall",clearance_m=clearance,endpoint_error_m=pe)
        return pose,reports
    pose,reports,q=fallback()
    use_joint_path(q)
    return pose,reports

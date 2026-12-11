"""Check extra wrist pitches using measured source geometry, nominal pad CAD and the deployed servo."""
from itertools import product

import mujoco
import numpy as np
from a3_dual_arm_sim.tasks.cookie_transfer import A3CookieTransferEnv
from servo_preview import preview


def pad_clearance(motion, state, opening, pose, goal, box, floor_offset):
    data = mujoco.MjData(motion.model)
    data.qpos[motion.addresses] = np.r_[state[:7], motion.right[:7]]
    fingers = ("L_finger_inner", "L_finger_outer")
    for name in fingers:
        joint = mujoco.mj_name2id(motion.model, mujoco.mjtObj.mjOBJ_JOINT, name+"_joint")
        if joint < 0:
            raise ValueError("Missing nominal finger joint")
        data.qpos[motion.model.jnt_qposadr[joint]] = (1-opening)*A3CookieTransferEnv.GRIPPER_RANGE_M
    mujoco.mj_kinematics(motion.model,data)
    tool = data.site_xpos[motion.site]
    rotation = data.site_xmat[motion.site].reshape(3,3)
    vertices = np.array(list(product((-1,1),repeat=3)))
    corners = []
    for name in fingers:
        geom = mujoco.mj_name2id(motion.model,mujoco.mjtObj.mjOBJ_GEOM,name+"_geom")
        if geom < 0 or motion.model.geom_type[geom] != mujoco.mjtGeom.mjGEOM_BOX:
            raise ValueError("Expected nominal rectangular finger pads")
        points = (vertices*motion.model.geom_size[geom])@data.geom_xmat[geom].reshape(3,3).T + data.geom_xpos[geom]
        corners.extend(((points-tool)@rotation)@pose[1].T+pose[0])
    local = (np.asarray(corners)-box.position)@box.rotation
    center = (goal.source_positions.mean(0)-box.position)@box.rotation
    return dict(floor=float(local[:,2].min()-floor_offset),
                wall=float(np.min(box.inner_half_size-np.max(abs(local[:,:2]),axis=0))),
                column=float(goal.half_size[0]-np.max(abs(local[:,0]-center[0]))))


def install(module):
    parent = module.ImageLoop
    class InnerPick(parent):
        def reachable_pick(self, goal, state):
            if super().reachable_pick(goal,state):
                return True
            if len(self.finished_bins)<2 or self.scene is None:
                return False
            width = np.ptp(goal.source_positions@goal.source_rotation[:,1])+2*goal.half_size[1]
            opening = float(np.clip((width-.0038)/.085,0,1))
            for degrees in (-16,16,-20,20,-24,24,-28,28):
                pose,trace = preview(self.motion,state,goal,degrees,opening)
                if pose is None:
                    continue
                clear = pad_clearance(self.motion,state,opening,pose,goal,self.scene.source_box,
                                      self.spec["source_floor_top_offset_m"])
                if min(clear.values()) < .001:
                    continue
                self.pitch=(*pose,degrees)
                self.emit("inner_group_pick_preview",column=goal.source_column,degrees=degrees,
                          clearance_m=clear,servo_pad_error_mm=trace[-1]["pad_error_mm"])
                return True
            return False
    module.ImageLoop = InnerPick

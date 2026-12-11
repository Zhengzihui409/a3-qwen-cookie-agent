"""Conservatively check the low portion of the opening gripper against measured occupied space."""
from itertools import product
import mujoco
import numpy as np
from a3_dual_arm_sim.tasks.cookie_transfer import A3CookieTransferEnv


def gripper_shapes(motion,state,opening):
    m=motion.model;d=mujoco.MjData(m)
    d.qpos[motion.addresses]=np.r_[state[:7],motion.right[:7]]
    shapes=[]
    for name in ("L_finger_inner","L_finger_outer"):
        j=mujoco.mj_name2id(m,mujoco.mjtObj.mjOBJ_JOINT,name+"_joint")
        if j<0:raise ValueError("Missing calibrated finger joint")
        d.qpos[m.jnt_qposadr[j]]=(1-opening)*A3CookieTransferEnv.GRIPPER_RANGE_M
    mujoco.mj_kinematics(m,d)
    pos=d.site_xpos[motion.site];r=d.site_xmat[motion.site].reshape(3,3)
    for name in ("L_finger_inner_geom","L_finger_outer_geom","L_2f85_base_collision"):
        gid=mujoco.mj_name2id(m,mujoco.mjtObj.mjOBJ_GEOM,name)
        if gid<0:raise ValueError("Missing gripper collision shape "+name)
        size=m.geom_size[gid]
        if m.geom_type[gid]==mujoco.mjtGeom.mjGEOM_CYLINDER:
            angle=np.arange(16)*np.pi/8
            outline=size[0]/np.cos(np.pi/16)*np.c_[np.cos(angle),np.sin(angle)]
            vertices=np.vstack([np.c_[outline,np.full(16,z)] for z in (-size[1],size[1])])
            edges=[(i,(i+1)%16) for i in range(16)]+[(16+i,16+(i+1)%16) for i in range(16)]+[(i,16+i) for i in range(16)]
        elif m.geom_type[gid]==mujoco.mjtGeom.mjGEOM_BOX:
            vertices=np.array(list(product((-1.,1.),repeat=3)))*size
            edges=[(i,i^k) for i in range(8) for k in (1,2,4) if i<(i^k)]
        else:raise ValueError("Unknown gripper collision geometry")
        vertices=(vertices@d.geom_xmat[gid].reshape(3,3).T+d.geom_xpos[gid]-pos)@r
        shapes.append((vertices,edges))
    return shapes


def below(points,edges,z):
    low=list(points[points[:,2]<=z])
    for i,j in edges:
        a,b=points[i],points[j]
        if (a[2]<z<b[2]) or (b[2]<z<a[2]):
            low.append(a+(b-a)*((z-a[2])/(b[2]-a[2])))
    return np.asarray(low)


def margin(pose,shapes,box,prior,half,floor):
    """All returned values are positive separation distances in metres."""
    safe=np.inf
    for vertices,edges in shapes:
        local=(vertices@pose.rotation.T+pose.position-box.position)@box.rotation
        low=below(local,edges,box.rim_z-box.position[2]+.001)
        if len(low):
            safe=min(safe,float((box.inner_half_size-np.max(abs(low[:,:2]),axis=0)).min()),
                     float(low[:,2].min()-floor))
        low=below(local,edges,floor+2*half[2]+.001)
        if len(low):
            lo,hi=low[:,:2].min(0),low[:,:2].max(0)
            for other in prior:
                sep=np.maximum(lo-(other[:2]+half[:2]),other[:2]-half[:2]-hi)
                safe=min(safe,float(sep.max()))
    return safe

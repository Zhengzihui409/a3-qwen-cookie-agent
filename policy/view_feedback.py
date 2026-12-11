"""Per-camera visibility at measured tray geometry and the effect of a real wrist observation."""
import numpy as np

CAMERAS=("front","left_wrist","right_wrist")


def rays(frame,world):
    optical=(world-frame.world_from_optical[:3,3])@frame.world_from_optical[:3,:3]
    z=optical[:,2]
    uv=(optical@frame.intrinsic.T)[:,:2]/np.maximum(z[:,None],1e-8)-.5
    uv=np.rint(uv).astype(int)
    h,w=frame.depth_m.shape
    inside=(z>.05)&(uv[:,0]>=0)&(uv[:,0]<w)&(uv[:,1]>=0)&(uv[:,1]<h)
    depth=np.full(len(z),np.nan)
    depth[inside]=frame.depth_m[uv[inside,1],uv[inside,0]]
    valid=inside&np.isfinite(depth)
    out=np.full(len(z),4,dtype=np.uint8) # outside field of view
    out[inside]=3                       # invalid depth
    out[valid]=2                        # behind predicted surface
    out[valid & (depth<z-.003)]=1       # nearer measured surface
    out[valid & (abs(depth-z)<=.003)]=0 # surface consistent with depth
    return out


def measure(packet,box,wall,floor):
    inner=np.asarray(box.inner_half_size)
    # Sample the face of the lip, away from corners. A nearby surface is not evidence of its identity.
    rim=[]
    for axis in (0,1):
        for sign in (-1,1):
            pts=np.zeros((20,3))
            pts[:,axis]=sign*(inner[axis]+wall)
            pts[:,1-axis]=np.linspace(-.85,.85,20)*inner[1-axis]
            pts[:,2]=box.rim_z-box.position[2];rim.append(pts)
    floor_xy=np.stack(np.meshgrid(np.linspace(-.9,.9,9)*inner[0],
                                  np.linspace(-.9,.9,15)*inner[1]),-1).reshape(-1,2)
    pts=np.vstack([*rim,np.c_[floor_xy,np.full(len(floor_xy),floor)]])@box.rotation.T+box.position
    values=np.array([rays(frame,pts) for frame in packet.rgbd.frames])
    def pct(x):return int(np.rint(100*np.mean(x)))
    cameras={}
    for cam,codes in zip(CAMERAS,values):
        edge=codes[:80].reshape(4,20)
        cameras[cam]=[pct(edge==0),pct(edge==1),pct(edge==4),pct(edge==3),pct(edge==2)]
    return dict(camera_rim_pct=cameras,edge_support_pct=[pct(e) for e in np.any(values[:,:80]==0,axis=0).reshape(4,20)],
                visible_floor_pct=pct(np.any(values[:,80:]==0,axis=0)))


class ViewFeedback:
    def __init__(self):
        self.memory={}
        self.before=None
        self.last_gain=None

    def observe_fits(self,loop,packet,scene):
        if scene is not None:self.memory["S"]=(packet.timestamp,scene.source_box)
        for key,item in getattr(loop,"trays_seen",{}).items():
            self.memory[key]=(packet.timestamp,item.target_box)

    def features(self,loop,packet,state):
        found=set(loop.trays_seen)
        if loop.trays_seen:found.add("S")
        info={}
        for key,(ts,box) in self.memory.items():
            floor=loop.spec["source_floor_top_offset_m" if key=="S" else "floor_offset_m"]
            info[key]=dict(fit_now=key in found,last_measured_age_s=round(packet.timestamp-ts,2),
                           **measure(packet,box,loop.spec["wall_thickness_m"],floor))
        return dict(visibility=info,source_runs=state.get("seen_source_runs",{}),
                    moves=sorted(m["id"] for m in state["transfers"]))

    @staticmethod
    def change(before,after,action):
        old=set(before["moves"]);new=set(after["moves"])
        a=before["visibility"];b=after["visibility"]
        return dict(action=action,added_transfers=len(new-old),lost_transfers=len(old-new),
                    available_before=len(old),available_after=len(new),target_gains={
                      k:dict(fit_before=a.get(k,{}).get("fit_now",False),fit_after=v["fit_now"],
                             floor_pct_delta=v["visible_floor_pct"]-a.get(k,{}).get("visible_floor_pct",0),
                             rim_pct_delta=round(float(np.mean(v["edge_support_pct"]))-
                                                 float(np.mean(a.get(k,{}).get("edge_support_pct",[0]))),1))
                      for k,v in b.items()},visible_source_before=before["source_runs"],visible_source_after=after["source_runs"])

    def decision(self,loop,packet,state):
        current=self.features(loop,packet,state)
        if self.before is not None:
            action,prior=self.before
            self.last_gain=self.change(prior,current,action)
            self.before=None
        enhanced=dict(state,visibility=current["visibility"],last_observation_effect=self.last_gain)
        return enhanced,current

    def commit(self,action,current):
        if action and action.startswith("O"):self.before=(action,current)

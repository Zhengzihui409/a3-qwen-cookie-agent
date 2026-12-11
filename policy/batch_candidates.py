"""Measured exposed source groups and contiguous clear landing space for 1–10 upright slabs."""
from dataclasses import dataclass
import numpy as np
from a3_batch_skills.visual_goals import floor_visibility, rectangle_samples


@dataclass(frozen=True)
class BatchGoal:
    index:int
    source_positions:np.ndarray
    source_rotation:np.ndarray
    target_positions_box:np.ndarray
    target_position:np.ndarray
    target_rotation:np.ndarray
    half_size:np.ndarray
    timestamp:float
    source_column:int
    source_clear_fraction:float
    target_empty_fraction:float

    def __post_init__(self):
        n=len(self.source_positions)
        if not 1<=n<=10:raise ValueError("Invalid batch size")
        for name,shape in dict(source_positions=(n,3),target_positions_box=(n,3),source_rotation=(3,3),
                               target_rotation=(3,3),target_position=(3,),half_size=(3,)).items():
            v=np.asarray(getattr(self,name),float).copy()
            if v.shape!=shape or not np.isfinite(v).all():raise ValueError(name)
            v.setflags(write=False);object.__setattr__(self,name,v)


def inventory(scene):
    xyz=np.asarray([o.position for o in scene.target_cookies],float).reshape(-1,3)
    return (xyz-scene.target_box.position)@scene.target_box.rotation


def measured_internal_gap(packet,scene,spec):
    """Detect a separated source run only with observed floor between its two visible ends."""
    box=scene.source_box;half=np.asarray(spec["cookie_half_size"])
    for col in {c.column for c in scene.source_cookies if c.column is not None}:
        xyz=np.array([c.position for c in scene.source_cookies if c.column==col])
        local=(xyz-box.position)@box.rotation
        local=local[np.argsort(local[:,1])]
        for edge in np.flatnonzero(np.diff(local[:,1])>.022):
            if edge<1 or len(local)-edge-1<2:continue
            a,b=local[edge],local[edge+1]
            x=(a[0]+b[0])/2
            xy=rectangle_samples([x-.015,a[1]+half[1]+.001],[x+.015,b[1]-half[1]-.001])
            if floor_visibility(packet.rgbd,box,xy,spec["source_floor_top_offset_m"])>=.9:return True
    return False


def sources(packet,scene,spec,n):
    box=scene.source_box;half=np.asarray(spec["cookie_half_size"])
    groups={}
    for col in sorted({o.column for o in scene.source_cookies if o.column is not None}):
        xyz=np.array([o.position for o in scene.source_cookies if o.column==col])
        if len(xyz)<n:continue
        xyz=xyz[np.argsort(xyz@box.rotation[:,1])]
        local=(xyz-box.position)@box.rotation
        for reverse in (False,True):
            data=local[::-1] if reverse else local
            take=data[:n];gaps=np.abs(np.diff(take[:,1]))
            if np.any((gaps<.0045)|(gaps>.0115)):continue
            width=np.ptp(take[:,1])+2*half[1]
            if width-.0038>.085:continue
            if len(data)>n:
                separation=abs(data[n,1]-take[-1,1])-2*half[1]
                if separation<.0012:continue
            x=take[:,0].mean()
            if reverse:y0,y1=take[:,1].max()+half[1]+.0007,box.inner_half_size[1]-.001
            else:y0,y1=-box.inner_half_size[1]+.001,take[:,1].min()-half[1]-.0007
            if y1<=y0:continue
            clear=floor_visibility(packet.rgbd,box,rectangle_samples([x-.018,y0],[x+.018,y1]),
                                   spec["source_floor_top_offset_m"])
            if clear>=.9:
                groups[col]=(xyz[-n:] if reverse else xyz[:n],float(clear))
                break
    return groups


def destinations(packet,scene,spec,n,placed=None):
    box=scene.target_box;half=np.asarray(spec["cookie_half_size"])
    slots=np.asarray(spec["target_slots_local"]);xs=np.unique(slots[:,0])
    if placed is None:placed=inventory(scene)
    occupied=np.argmin(abs(placed[:,:1]-xs),axis=1) if len(placed) else []
    result={};pitch=2*half[1]+.00035;space=(n-1)*pitch+2*half[1]
    # Include release clearance on either side; actual held offsets are checked again after lift.
    margin=.0038; floor=spec["floor_offset_m"]
    for col,x in enumerate(xs):
        same=placed[np.asarray(occupied,dtype=int)==col]
        remaining=int(np.isclose(slots[:,0],x).sum())-len(same)
        if n>remaining:continue
        y0,y1=-box.inner_half_size[1],box.inner_half_size[1]
        occupied_y=sorted(float(q[1]) for q in same)
        intervals=list(zip([y0,*[y+half[1] for y in occupied_y]],
                           [*[y-half[1] for y in occupied_y],y1]))
        for lo,hi in sorted(intervals,key=lambda item:item[1]-item[0],reverse=True):
            if hi-lo<space+2*margin:continue
            # Pack toward the far end while keeping the pad off the wall and previous objects.
            center=np.clip(hi-(hi-lo)*n/(2*remaining),lo+margin+space/2,hi-margin-space/2)
            ys=center+(np.arange(n)-(n-1)/2)*pitch
            dest=np.column_stack([np.full(n,x),ys,np.full(n,floor+half[2])])
            lower=[x-half[0]+.001,ys[0]-half[1]+.0005]
            upper=[x+half[0]-.001,ys[-1]+half[1]-.0005]
            clear=floor_visibility(packet.rgbd,box,rectangle_samples(lower,upper),floor)
            if clear>=.9:
                result[col]=(dest,float(clear));break
    return result


def goals_for_count(packet,scene,spec,n,targets=None):
    if targets is None:targets=destinations(packet,scene,spec,n)
    if not targets:return {}
    source=sources(packet,scene,spec,n)
    return {(col,idx):BatchGoal(idx,xyz,scene.source_box.rotation,dest,scene.target_box.position,
             scene.target_box.rotation,np.asarray(spec["cookie_half_size"]),packet.timestamp,int(col),cc,dc)
            for col,(xyz,cc) in source.items() for idx,(dest,dc) in targets.items()}

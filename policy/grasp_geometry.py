"""Measure the common fore/aft lean of the five top faces from calibrated depth."""
import numpy as np
from dataclasses import replace
from a3_batch_skills.rgbd import unproject
from lateral import top_edge_center, apply_measurement

def measure_lean(packet, scene, spec, goal):
    box=scene.source_box
    local=(goal.source_positions-box.position)@box.rotation
    hx,hy,hz=spec['cookie_half_size']
    votes=[]
    for cam,f in enumerate(packet.rgbd.frames):
        p=(unproject(f)-box.position)@box.rotation
        # Centered derivatives within the same top face; depth discontinuities and side faces are excluded.
        step=1
        mid=p[step:-step,step:-step]
        dx=p[step:-step,2*step:]-p[step:-step,:-2*step]
        dy=p[2*step:,step:-step]-p[:-2*step,step:-step]
        n=np.cross(dx,dy)
        good=(np.isfinite(n).all(axis=2)&(np.abs(n[:,:,2])>1e-10)&(np.linalg.norm(dx,axis=2)<.007)&(np.linalg.norm(dy,axis=2)<.007))
        with np.errstate(divide='ignore',invalid='ignore'):
            sx=n[:,:,0]/n[:,:,2]; sy=n[:,:,1]/n[:,:,2]
        rgb=f.rgb[step:-step,step:-step].astype(float)
        top=spec['source_floor_top_offset_m']+2*hz
        valid=good&(np.abs(sx)<.08)&(np.abs(sy)<.28)&(np.abs(mid[:,:,2]-top)<.004)&(np.ptp(rgb,axis=2)>40)
        for i,(x,y,_) in enumerate(local):
            mask=valid&(abs(mid[:,:,0]-x)<.65*hx)&(abs(mid[:,:,1]-y)<.90*hy)
            if mask.sum()>=8:
                vals=np.degrees(-np.arctan(sy[mask]))
                counts,edges=np.histogram(vals,bins=np.arange(-15.5,16.5,1.))
                peak=edges[int(np.argmax(counts))]+.5
                flat=vals[np.abs(vals-peak)<.8]
                if len(flat)>=8 and len(flat)>=.20*len(vals):
                    votes.append((i,cam,float(np.median(flat))))
    by_slab=[np.median([v for idx,cam,v in votes if idx==i]) for i in sorted({i for i,cam,v in votes})]
    middle=np.median(by_slab) if by_slab else 0.
    by_slab=[v for v in by_slab if abs(v-middle)<=2.]
    if len(by_slab)<3:
        return 0.,votes
    angle=float(np.median(by_slab))
    return (angle if 2.5<=abs(angle)<=14 else 0.),votes

def corrected(packet,scene,spec,goal,tilt=False):
    e=top_edge_center(packet.rgbd,scene.source_box,spec,goal)
    if e['valid'] and abs(e['lateral_correction_m'])>.002:
        goal=apply_measurement(packet,scene,spec,goal,e)
    angle=0.
    if tilt:
        angle,_=measure_lean(packet,scene,spec,goal)
        if angle:
            a=np.deg2rad(angle);c,s=np.cos(a),np.sin(a)
            rotation=goal.source_rotation@np.array([[1,0,0],[0,c,-s],[0,s,c]])
            goal=replace(goal,source_rotation=rotation,source_positions=goal.source_positions+(scene.source_box.rotation[:,2]-rotation[:,2])*spec['cookie_half_size'][2])
    return goal, e.get('lateral_correction_m') if e['valid'] else None,angle

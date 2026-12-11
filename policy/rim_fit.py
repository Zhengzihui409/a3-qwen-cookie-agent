"""Refine a coarse rim proposal with measured cross-sections of at least three sides."""
from dataclasses import replace
import numpy as np
from a3_batch_skills.rgbd import unproject
from rim_templates import fit_supported_sides

def refine_rims(packet,spec,scene):
    coarse=fit_supported_sides(packet,spec,scene)
    top=[]
    for frame in packet.rgbd.frames:
        xyz=unproject(frame);rgb=frame.rgb.astype(float)
        mask=(abs(xyz[:,:,2]-scene.target_box.rim_z)<.0007)&(rgb.min(2)>40)&(np.ptp(rgb,axis=2)<40)
        top.append(xyz[mask,:2])
    top=np.vstack(top)
    wall=spec['wall_thickness_m']
    half=np.asarray(spec['target_inner_half_size'])+wall
    result=[]
    for fit in coarse:
        center=fit.position[:2].copy();rotation=fit.rotation[:2,:2].copy()
        nearby=top[np.linalg.norm(top-center,axis=1)<np.linalg.norm(half)+.015]
        for _ in range(5):
            local=(nearby-center)@rotation
            samples=[];lines=set()
            for axis in (0,1):
                tangent=1-axis
                for sign in (-1,1):
                    for t in np.linspace(-.74,.74,21)*half[tangent]:
                        sel=(abs(local[:,tangent]-t)<.0014)&(abs(local[:,axis]-sign*half[axis])<wall+.010)
                        points=local[sel,axis]
                        if len(points)<5:continue
                        low,high=np.quantile(points,[.03,.97])
                        if not 1.4*wall<=high-low<=2.5*wall:continue
                        residual=(high+low)/2-sign*half[axis]
                        samples.append(([1,0,-t] if axis==0 else [0,1,t],residual,(axis,sign)))
                        lines.add((axis,sign))
            if len(lines)<3 or len(samples)<23:break
            X=np.array([x for x,y,side in samples]);y=np.array([y for x,y,side in samples])
            delta=np.linalg.lstsq(X,y,rcond=None)[0]
            keep=np.abs(y-X@delta)<.0014
            counts={side:sum(flag for (_,_,s),flag in zip(samples,keep) if s==side) for side in lines}
            if keep.sum()<23 or sum(n>=5 for n in counts.values())<3:break
            delta=np.linalg.lstsq(X[keep],y[keep],rcond=None)[0]
            if np.linalg.norm(delta[:2])>.012 or abs(delta[2])>.15:break
            center+=rotation@delta[:2]
            c,s=np.cos(delta[2]),np.sin(delta[2]);rotation=rotation@np.array([[c,-s],[s,c]])
            if np.linalg.norm(delta[:2])<.0002 and abs(delta[2])<.002:
                rot=fit.rotation.copy();rot[:2,:2]=rotation
                pos=fit.position.copy();pos[:2]=center
                result.append(replace(fit,position=pos,rotation=rot))
                break
    return result

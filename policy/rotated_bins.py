"""Recover rectangular target rims at arbitrary yaw using only calibrated depth and color."""
import numpy as np
from dataclasses import replace
from scipy import ndimage, signal
from a3_batch_skills.rgbd import unproject
from a3_batch_skills.rgbd_localization import BoxEstimate, LocalizationFailure, minimum_rectangle


def detect_bins(packet,spec,source,table_z):
    inner=np.array(spec['target_inner_half_size'])
    wall=spec['wall_thickness_m']
    outer=inner+2*wall
    fits=[]
    for frame in packet.rgbd.frames:
        pts=unproject(frame)
        color=frame.rgb.astype(float)
        white=(color.min(2)>80)&(np.ptp(color,axis=2)<40)
        white&=np.isfinite(pts).all(2)&(pts[:,:,2]>table_z+.008)&(pts[:,:,2]<table_z+.080)
        labels,count=ndimage.label(white)
        for i,roi in enumerate(ndimage.find_objects(labels),1):
            if roi is None:continue
            pp=pts[roi][labels[roi]==i]
            if len(pp)<300:continue
            hist,edges=np.histogram(pp[:,2],bins=np.arange(table_z+.008,table_z+.081,.0004))
            peaks,_=signal.find_peaks(np.r_[0,hist,0],height=max(80,.025*len(pp)))
            if not len(peaks):continue
            height=edges[peaks[-1]-1]+.0002
            top=pp[np.abs(pp[:,2]-height)<.00065]
            if len(top)<150:continue
            try:base,_,_=minimum_rectangle(top[:,:2])
            except (ValueError,RuntimeError):continue
            for R in (base,base@np.array([[0,-1],[1,0]])):
                xy=top[:,:2]@R
                low,high=xy.min(0),xy.max(0)
                extent=high-low
                # All four sides required for a new identity.
                residual=np.abs(extent-2*outer)
                if np.max(residual)>.0025:continue
                corners=.5*(high+low)@R.T
                if np.linalg.norm(corners-source.position[:2])<.07:continue
                rim=float(np.median(top[:,2]))
                rot=np.eye(3);rot[:2,:2]=R
                fits.append(BoxEstimate(np.r_[corners,rim-spec['wall_height_m']],rot,inner,rim,4,float(max(residual))))
    unique=[]
    for fit in sorted(fits,key=lambda b:b.extent_error_m):
        if all(np.linalg.norm(fit.position-b.position)>.009 for b in unique):
            unique.append(fit)
    return unique


def select_next(packet,spec,scene,localizer,finished,active):
    all_bins=detect_bins(packet,spec,scene.source_box,scene.table_z)
    available=[b for b in all_bins if all(np.linalg.norm(b.position-gu.position)>.025 for gu in finished)]
    if active is not None:
        available=[b for b in available if np.linalg.norm(b.position-active.position)<.006]
    if not available:
        raise LocalizationFailure('No current four-sided rim fit for another target')
    target=min(available,key=lambda b:np.linalg.norm(b.position-finished[-1].position))
    if active is not None and np.sum(target.rotation[:,:2]*active.rotation[:,:2])<0:
        target=replace(target,rotation=target.rotation@np.diag([-1.,-1.,1.]))
    entries=[]
    for frame in packet.rgbd.frames:
        for obj in localizer._cookies(frame,unproject(frame),target,source=False):
            if not any(np.linalg.norm(obj.position-e.position)<.0045 for e in entries):
                entries.append(obj)
    return replace(scene,target_box=target,target_cookies=tuple(entries))

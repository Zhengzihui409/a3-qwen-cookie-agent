"""Score both horizontal axis assignments and return fits in the tray's physical slot frame."""
from dataclasses import replace
import numpy as np
from a3_batch_skills.rgbd_localization import RGBDLocalizer, LocalizationFailure


def canonical_box(box,dimensions):
    quarter_turn=np.array([[0.,-1.,0.],[1.,0.,0.],[0.,0.,1.]])
    rotation=box.rotation@quarter_turn
    # A rectangular rim has no arrow. Pick a consistent sign near vertical as well.
    if ((abs(rotation[0,0])>=.2 and rotation[0,0]<0) or
            (abs(rotation[0,0])<.2 and rotation[1,0]>0)):
        rotation=rotation@np.diag([-1.,-1.,1.])
    return replace(box,rotation=rotation,inner_half_size=np.asarray(dimensions,float).copy())


def install():
    original=RGBDLocalizer._boxes
    if getattr(original,"dual_target_axes",False):return

    def fit(detector,frame,points,table_z):
        spec=detector.spec
        target=np.asarray(spec["target_inner_half_size"])
        if np.isclose(target[0],target[1]):return original(detector,frame,points,table_z)
        # The multi-view localizer also calls this routine with two copies of
        # one tray's dimensions when two different cameras see the two trays.
        same=np.array_equal(spec["source_inner_half_size"],target)
        alternate=dict(spec,target_inner_half_size=target[::-1])
        if same:alternate["source_inner_half_size"]=target[::-1]
        candidates=[]
        rejected=None
        for swapped in (False,True):
            try:
                a,b=original(RGBDLocalizer(alternate) if swapped else detector,frame,points,table_z)
                if not same and np.linalg.norm(a.position[:2]-b.position[:2])<.025:
                    raise LocalizationFailure("Source and destination rims overlap")
            except LocalizationFailure as exc:
                if rejected is None:rejected=exc
                continue
            if swapped:
                b=canonical_box(b,target)
                if same:a=canonical_box(a,target)
            cost=b.extent_error_m+.003*(4-b.supported_sides)
            candidates.append((cost,swapped,a,b))
        if not candidates:raise rejected
        _,_,source,destination=min(candidates,key=lambda item:item[:2])
        return source,destination
    fit.dual_target_axes=True
    RGBDLocalizer._boxes=fit

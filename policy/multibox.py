"""Second-box experiment. This module is installed only in the separate validation run."""
import cv2
import numpy as np
from a3_batch_skills.rgbd_localization import LocalizationFailure
from visual_targets import project
from rotated_bins import select_next
from multibox_base import bin_controller as base_bins


def bin_controller(parent):
    class MeasuredBins(base_bins(parent)):
        def __init__(self,*args,**kwargs):
            super().__init__(*args,**kwargs)
            self.normal_fit=type(self.localizer)._boxes.__get__(self.localizer)
        def scene_from(self,packet):
            if not self.finished_bins:
                return super().scene_from(packet)
            # Get the current source observations. Fit the rotated destinations independently.
            self.localizer._boxes=self.normal_fit
            scene=super().scene_from(packet)
            if scene is None:return None
            try:
                self.scene=select_next(packet,self.spec,scene,self.localizer,self.finished_bins,self.active_box)
                return self.scene
            except LocalizationFailure as exc:
                self.scene=None
                self.visual_error=str(exc)
                return None
        def choose_pick(self,packet,scene):
            if not self.finished_bins:
                return super().choose_pick(packet,scene)
            ask=self.api.ask
            def current_tray(stage,prompt,image):
                if stage=='raw_front':
                    box=scene.target_box
                    poly=[]
                    for x,y in [(-1,-1),(-1,1),(1,1),(1,-1)]:
                        pt=box.position+box.rotation@np.r_[np.array([x,y])*box.inner_half_size,0.]
                        pt[2]=box.rim_z
                        poly.append(project(packet.rgbd.frames[0],pt))
                    image=image.copy()
                    cv2.polylines(image,[np.rint(poly).astype(np.int32)],True,(230,224,10),2)
                    prompt+=' 已完成的盒子不要再放。当前目标盒的盒沿标为青色，请在这个盒内选放置位置。'
                return ask(stage,prompt,image)
            self.api.ask=current_tray
            try:
                return super().choose_pick(packet,scene)
            finally:
                self.api.ask=ask
    return MeasuredBins

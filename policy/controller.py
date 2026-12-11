"""Run after the frozen multi-box controller is installed. No simulator state is available here."""
from dataclasses import replace
import numpy as np
from a3_batch_skills.rgbd import unproject
from a3_batch_skills.rgbd_localization import LocalizationFailure
from observed_walls import estimates

def install(live, *, use_history=False):
    previous=live.ImageLoop
    class ObservedWalls(previous):
        def scene_from(self,packet):
            scene=super().scene_from(packet)
            if use_history and self.finished_bins and self.phase=="VERIFY" and len(self.completed)>=self.box_capacity-1:
                if scene is not None and packet.timestamp-getattr(self,"last_rim_scan",-100.)>=.4:
                    self.remember(packet,scene)
            if scene is not None or len(self.finished_bins)<2:
                return scene
            if self.visual_error!="No current four-sided rim fit for another target":
                return None
            try:
                base=self.localizer.observe(packet.rgbd)
            except LocalizationFailure:
                return None
            fits=estimates(packet,self.spec,base)
            if use_history:
                from rim_history import current_points,confirm
                xyz,rgb=current_points(packet,base.target_box.rim_z)
                outer=np.asarray(self.spec["target_inner_half_size"])+2*self.spec["wall_thickness_m"]
                for ts,old in getattr(self,"measured_trays",[]):
                    if not 0<=packet.timestamp-ts<=12 or abs(old.rim_z-base.target_box.rim_z)>.001:continue
                    if any(np.linalg.norm(old.position-b.position)<.025 for b in [*self.finished_bins,*fits]):continue
                    error=confirm(xyz,rgb,old.position[:2],old.rotation[:2,:2],old.rim_z,outer)
                    if error is None:continue
                    fits.append(old)
                    self.emit("rim_reconfirmed",center=old.position.tolist(),age_s=packet.timestamp-ts,
                              current_edge_error_mm=(1000*np.asarray(error)).tolist())
            fresh=[b for b in fits if all(np.linalg.norm(b.position-p.position)>.025 for p in self.finished_bins)]
            if self.active_box is not None:
                fresh=[b for b in fresh if np.linalg.norm(b.position-self.active_box.position)<.006]
            if not fresh:return None
            target=min(fresh,key=lambda b:np.linalg.norm(b.position-self.finished_bins[-1].position))
            if self.active_box is not None and (target.rotation[:,:2]*self.active_box.rotation[:,:2]).sum()<0:
                target=replace(target,rotation=target.rotation@np.diag([-1.,-1.,1.]))
            objects=[]
            for frame in packet.rgbd.frames:
                for cookie in self.localizer._cookies(frame,unproject(frame),target,source=False):
                    if all(np.linalg.norm(cookie.position-x.position)>.0045 for x in objects):
                        objects.append(cookie)
            self.scene=replace(base,target_box=target,target_cookies=tuple(objects))
            self.visual_error=None
            self.emit("rediscovered_rim",finished_boxes=len(self.finished_bins),center=target.position.tolist(),
                      geometric_residual_m=target.extent_error_m)
            return self.scene
        def remember(self,packet,scene):
            self.last_rim_scan=packet.timestamp
            fits=estimates(packet,self.spec,scene)
            # Weak partial confirmations can never extend a record's lifetime.
            retained=[(ts,b) for ts,b in getattr(self,"measured_trays",[])
                      if 0<=packet.timestamp-ts<=12 and all(np.linalg.norm(b.position-d.position)>.025 for d in fits)]
            self.measured_trays=retained+[(packet.timestamp,b) for b in fits]
    live.ImageLoop=ObservedWalls

"""Stage-specific positive RGB-D evidence. No oracle inputs and no changes to scoring."""
from dataclasses import replace
from types import SimpleNamespace
import numpy as np
from a3_batch_skills.rgbd import unproject
from a3_batch_skills.rgbd_localization import RGBDLocalizer,LocalizationFailure
from a3_continuability.observation_clearance import observation_lift
from rim_history import current_points,confirm


def install(module):
    parent=module.ImageLoop
    class StageRecovery(parent):
        def __init__(self,*args,**kwargs):
            super().__init__(*args,**kwargs)
            self.last_full_tray_fits={}
            self.source_view_pose=None
            self.source_return_batch=None
            self.returning_to_source=False

        def choose_pick(self,packet,scene):
            old_pending=self.pending
            result=super().choose_pick(packet,scene)
            if old_pending is None and self.pending is not None:
                # Remember only where the physical wrist could see a certified transfer.
                # Source cookies, clearance and slot measurements expire with the transfer.
                rim=max(scene.source_box.rim_z,scene.target_box.rim_z,*(b.rim_z for b in self.tray_anchors.values()))
                if packet.pad_midpoint_world[2]>rim+.065:
                    p,r=self.motion.pose(packet.observation["observation.state"])
                    self.source_view_pose=(packet.timestamp,p.copy(),r.copy(),rim)
            return result

        def _refined_view(self,packet):
            # A good view of the release tray cannot terminate a return to the source.
            if self.returning_to_source:return False
            return super()._refined_view(packet)

        def act(self,packet,*,fresh=True):
            phase=self.phase
            if self.returning_to_source and phase=="VIEW" and packet.pad_midpoint_world[2]<=self.source_return_rim+.02:
                self.fail("Insufficient measured clearance during source observation")
                return self.motion.hold(self.opening)
            action=super().act(packet,fresh=fresh)
            if self.returning_to_source and self.phase not in ("VIEW","VIEW_LIFT"):
                self.returning_to_source=False
                self.emit("source_view_return_ended",next_phase=self.phase)
            if (fresh and phase==self.phase=="LOCATE" and self.age>=5 and self.finished_bins
                    and self.pending is None and not self.trays_seen
                    and "source" in (self.visual_error or "").lower()
                    and self.source_return_batch!=len(self.completed)
                    and self.source_view_pose is not None):
                self.try_source_view_return(packet)
            return action

        def try_source_view_return(self,packet):
            ts,p,r,old_rim=self.source_view_pose
            if not 0<=packet.timestamp-ts<=60 or packet.jaw_gap_m is None or packet.jaw_gap_m<=.0347:return
            state=packet.observation["observation.state"]
            rim=max((b.rim_z for b in self.tray_anchors.values()),default=old_rim)
            rim=max(old_rim,rim)
            pos,rot=self.motion.pose(state)
            lift,delta=observation_lift(pos,packet.pad_midpoint_world,rim)
            self.source_return_batch=len(self.completed)
            if delta>=.001:
                pe,re=self.motion.pose_error(state,lift,rot)
                if pe>.0025 or re>.065:
                    self.emit("source_view_return_unreachable")
                    return
            self.after_view="LOCATE"
            self.view_goal=(p,r)
            self.source_return_rim=rim
            self.returning_to_source=True
            self.emit("source_view_return",reference_age_s=packet.timestamp-ts,additional_lift_m=delta)
            if delta>=.001:self.transition("VIEW_LIFT",(lift,rot))
            else:self.transition("VIEW",self.view_goal)

        def fit_decision_scene(self,packet):
            scene=super().fit_decision_scene(packet)
            for key,view in self.trays_seen.items():
                self.last_full_tray_fits[key]=(packet.timestamp,view.target_box)
            return scene

        def scene_from(self,packet):
            ordinary=super().scene_from(packet)
            if ordinary is not None or self.phase not in ("VERIFY","LOCATE"):return ordinary
            if not self.tray_anchors or not (self.phase=="VERIFY" or self.tray_verified):return None
            # A historical tray is only an identity hypothesis. Require two measured
            # perpendicular rim edges in the CURRENT packet before giving it to either gate.
            candidates={}
            clouds=[unproject(f) for f in packet.rgbd.frames]
            for key,anchor in self.tray_anchors.items():
                if self.tray_done(key) or ((self.phase=="VERIFY" or self.pending is not None) and key!=self.selected_tray):continue
                ts,b=self.last_full_tray_fits.get(key,(None,anchor))
                if ts is None or not 0<=packet.timestamp-ts<=60:continue
                if any(k!=key and np.linalg.norm(other.position-b.position)<.025 for k,other in self.tray_anchors.items()):continue
                xyz,rgb=current_points(packet,b.rim_z)
                dims=np.asarray(self.spec["target_inner_half_size"])+2*self.spec["wall_thickness_m"]
                err=confirm(xyz,rgb,b.position[:2],b.rotation[:2,:2],b.rim_z,dims)
                if err is None:continue
                objs=self.collect_instances(packet,clouds,b,source=False)
                candidates[key]=(b,objs,err)
            if not candidates:return None
            if self.phase=="VERIFY":
                b,objs,err=candidates[self.selected_tray]
                self.emit("independent_target_verification",tray=self.selected_tray,count=len(objs),
                          edge_residual_mm=(1000*np.asarray(err)).tolist())
                # This object goes only to the release count/settling gate. There is
                # deliberately no source box or source group to use for a transfer.
                return SimpleNamespace(target_box=b,target_cookies=objs)
            try:base=self.localizer.observe(packet.rgbd)
            except LocalizationFailure:
                # Recover source independently, with the same dimensional and support tests.
                spec=dict(self.spec,target_inner_half_size=self.spec["source_inner_half_size"],
                          wall_height_m=self.spec["source_wall_top_offset_m"])
                detector=RGBDLocalizer(spec);fits=[]
                for f,points in zip(packet.rgbd.frames,clouds):
                    try:fits.append(detector._boxes(f,points,.75)[0])
                    except LocalizationFailure:pass
                if not fits:return None
                src=min(fits,key=lambda x:x.extent_error_m+.003*(4-x.supported_sides))
                if any(np.linalg.norm(other.position-src.position)>.005 or
                       np.arccos(np.clip((np.trace(other.rotation.T@src.rotation)-1)/2,-1,1))>np.deg2rad(2)
                       for other in fits):return None
                from a3_batch_skills.rgbd_localization import VisualScene
                src_objs=self.collect_instances(packet,clouds,src,source=True)
                b,objs,_=next(iter(candidates.values()))
                base=VisualScene(src,b,src_objs,objs,packet.timestamp,.75)
            for key,(b,objs,err) in candidates.items():
                self.trays_seen[key]=replace(base,target_box=b,target_cookies=objs)
            key=self.selected_tray if self.pending is not None else next(iter(candidates))
            self.scene=self.trays_seen[key];self.visual_error=None
            self.emit("current_edges_reidentified_target",tray=key,edge_residual_mm=(1000*np.asarray(candidates[key][2])).tolist())
            # Weak edge confirmations must not renew the full-fit timestamp or its lifetime.
            return self.scene

        def collect_instances(self,packet,clouds,box,*,source):
            result=[]
            for f,points in zip(packet.rgbd.frames,clouds):
                for o in self.localizer._cookies(f,points,box,source=source):
                    if all(np.linalg.norm(o.position-e.position)>.0045 for e in result):result.append(o)
            return tuple(result)
    module.ImageLoop=StageRecovery

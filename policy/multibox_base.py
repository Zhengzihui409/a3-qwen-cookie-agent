"""Keep a separate release ledger and RGB-D rim association for each destination."""
import numpy as np
from a3_batch_skills.rgbd_localization import LocalizationFailure
from visual_targets import ReleaseWindow, regions


def bin_controller(parent):
    class MultiBox(parent):
        def __init__(self,*args,**kwargs):
            super().__init__(*args,**kwargs)
            self.finished_bins=[]
            self.finished_goals=[]
            self.active_box=None
            self.box_capacity=len(regions(self.spec))
            self.task_batches=self.max_batches
            original=self.localizer._boxes
            def open_box(frame,points,table_z):
                search=points
                if self.finished_bins:
                    search=points.copy()
                    for box in self.finished_bins:
                        local=(points-box.position)@box.rotation
                        belongs=np.all(np.abs(local[:,:,:2])<=box.inner_half_size+.009,axis=2)
                        search[belongs]=np.nan
                source,target=original(frame,search,table_z)
                if self.active_box is not None and np.linalg.norm(target.position-self.active_box.position)>.009:
                    raise LocalizationFailure('RGB-D fit is for a different destination box')
                return source,target
            self.localizer._boxes=open_box

        def choose_pick(self,packet,scene):
            super().choose_pick(packet,scene)
            if self.pending is not None and self.active_box is None:
                self.active_box=scene.target_box

        def act(self,packet,*,fresh=True):
            self.max_batches=self.box_capacity
            local=self.completed[len(self.finished_goals):]
            self.completed=local
            try:
                action=super().act(packet,fresh=fresh)
                if self.phase=='DONE' and len(local)+len(self.finished_goals)<self.task_batches:
                    self.finished_bins.append(self.active_box)
                    self.finished_goals.extend(local)
                    local=[]
                    self.active_box=None
                    self.pending=self.approved=self.goal=self.scene=None
                    self.source_column='auto'
                    self.view_attempt=0
                    self.view_focus='source_entry'
                    self.blocked_region=None
                    self.clear_views.clear()
                    self.release=ReleaseWindow()
                    self.emit('box_verified',count=len(self.finished_bins))
                    self._locate_after_observation('next_visible_destination')
            finally:
                self.completed=self.finished_goals+local
                self.max_batches=self.task_batches
            return action
    return MultiBox

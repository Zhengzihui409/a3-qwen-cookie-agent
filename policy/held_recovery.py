"""Apply free-space transit validation and refit tilted grasps in measured source axes."""
from a3_continuability import placement_planning,sensor_batch_loop
from a3_continuability.batch_vision import LocalizationError
from variable_held import fit_batch
import free_transit


def install(module):
    parent=module.ImageLoop
    class HeldRecovery(parent):
        def fit_held(self,packet):
            original_fit=sensor_batch_loop.localize_held_batch
            original_plan=placement_planning.choose_placement
            def fit(frames,pos,rot,pad,half,*,source_floor_z,**kwargs):
                try:return original_fit(frames,pos,rot,pad,half,source_floor_z=source_floor_z,**kwargs)
                except LocalizationError:
                    items=fit_batch(frames,pos,rot,pad,half,source_floor_z,len(self.goal.source_positions),
                                    self.goal.source_rotation)
                    self.emit("held_axes_refit",measured_count=len(items))
                    return items
            def plan(*args,**kwargs):return free_transit.plan(self,original_plan,*args,**kwargs)
            sensor_batch_loop.localize_held_batch=fit
            placement_planning.choose_placement=plan
            try:return super().fit_held(packet)
            finally:
                sensor_batch_loop.localize_held_batch=original_fit
                placement_planning.choose_placement=original_plan
    module.ImageLoop=HeldRecovery

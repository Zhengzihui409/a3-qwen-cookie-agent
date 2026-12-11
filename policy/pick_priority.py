"""Use the larger wrist-angle set only after the ordinary visual candidate set is empty."""
from a3_batch_skills.rgbd_localization import LocalizationFailure
import inner_pick


def install(module):
    ordinary = module.ImageLoop
    inner_pick.install(module)
    wide = module.ImageLoop
    class Prioritized(wide):
        def choose_pick(self,packet,scene):
            if self.pending is not None:
                self.allow_wide_pick=True
            try:
                return super().choose_pick(packet,scene)
            except LocalizationFailure as exc:
                if (getattr(self,"allow_wide_pick",False) or len(self.finished_bins)<2 or
                        "Observed group outside grasp IK tolerance" not in str(exc)):
                    raise
                self.allow_wide_pick=True
                return super().choose_pick(packet,scene)
            finally:
                self.allow_wide_pick=False

        def reachable_pick(self,goal,state):
            if getattr(self,"allow_wide_pick",False):
                return super().reachable_pick(goal,state)
            return ordinary.reachable_pick(self,goal,state)
    module.ImageLoop=Prioritized

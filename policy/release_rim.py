"""Refresh the active tray from a full RGB-D fit before looking back at the source."""
import numpy as np


def install(live):
    parent = live.ImageLoop
    class ReleaseRim(parent):
        def scene_from(self, packet):
            scene = super().scene_from(packet)
            if (scene is None or self.phase != "LOCATE" or self.active_box is None
                    or len(self.finished_bins) < 2 or not self.completed):
                return scene
            batch = (len(self.finished_bins), len(self.completed))
            if getattr(self,"release_rim_batch",None) == batch:
                return scene
            self.remember(packet, scene)
            for timestamp, box in self.measured_trays:
                displacement = np.linalg.norm(box.position-self.active_box.position)
                if timestamp == packet.timestamp and displacement < .006:
                    self.release_rim_batch = batch
                    self.emit("active_rim_measured_after_release",box=batch[0]+1,
                              local_completed=batch[1], center_difference_mm=float(1000*displacement))
                    break
            return scene
    live.ImageLoop = ReleaseRim

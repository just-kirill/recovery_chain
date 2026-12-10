"""Can-only pick-and-place task with a configurable destination compartment."""

from belief_srs.envs.pick_place_pose import PickPlacePose


class PickPlaceCanTarget(PickPlacePose):
    """Keep can identity/sensors while assigning its goal to another bin.

    Bin 0 is closest to the default Panda base. Bin 3 restores Robosuite's
    original can destination. Reapply the goal on resets, including loading
    older XML snapshots, without modifying those snapshot files.
    """

    def __init__(self, target_bin_id=0, **kwargs):
        if isinstance(target_bin_id, bool) or not isinstance(target_bin_id, int) or target_bin_id not in range(4):
            raise ValueError("Can target_bin_id must be an integer from 0 to 3")
        self.can_target_bin_id = target_bin_id
        super().__init__(object_type="can", **kwargs)

    def _setup_references(self):
        super()._setup_references()
        can_id = self.object_to_id["can"]
        self.target_bin_placements[can_id] = self.target_bin_placements[self.can_target_bin_id].copy()

    def _reset_internal(self):
        super()._reset_internal()
        # Robosuite places every visual marker at its original compartment.
        # Move just the can marker after that placement, also for XML resets.
        marker = self.obj_body_id["VisualCan"]
        can_id = self.object_to_id["can"]
        self.sim.model.body_pos[marker, :2] = self.target_bin_placements[can_id, :2]
        self.sim.forward()

    def not_in_bin(self, obj_pos, bin_id):
        # The parent success check passes the object index (can=3), whereas
        # geometric containment must use the newly assigned compartment.
        if bin_id == self.object_to_id["can"]:
            bin_id = self.can_target_bin_id
        return super().not_in_bin(obj_pos, bin_id)

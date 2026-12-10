"""Sphere pick-place task using the standard arena, sensors, and controllers."""

import numpy as np
from robosuite.environments.manipulation.pick_place import PickPlace
from robosuite.models.objects import BallObject
from robosuite.models.tasks import ManipulationTask


class PickPlaceSphere(PickPlace):
    def __init__(self, radius=0.025, target_bin_id=0, spawn_margin=0.05, **kwargs):
        if isinstance(radius, bool) or not isinstance(radius, (int, float)) or not np.isfinite(radius) or radius <= 0:
            raise ValueError("Sphere radius must be a positive finite number in meters")
        if isinstance(target_bin_id, bool) or not isinstance(target_bin_id, int) or target_bin_id not in range(4):
            raise ValueError("Sphere target_bin_id must be an integer from 0 to 3")
        if isinstance(spawn_margin, bool) or not isinstance(spawn_margin, (int, float)) or not np.isfinite(spawn_margin) or spawn_margin < 0.01:
            raise ValueError("Sphere spawn_margin must be finite and at least 0.01 meters")
        self.radius = radius
        self.sphere_target_bin_id = target_bin_id
        self.spawn_margin = spawn_margin
        # Reuse the otherwise inactive milk slot; other objects keep their IDs.
        super().__init__(single_object_mode=2, object_type="milk", **kwargs)

    def _load_model(self):
        super()._load_model()
        self.obj_names[0] = "Sphere"
        self.object_to_id.pop("milk", None)
        self.object_to_id["sphere"] = 0
        self.objects[0] = BallObject(
            name="Sphere", size=[self.radius], density=150,
            friction=[0.95, 0.3, 0.1], solref=[0.001, 1], solimp=[0.998, 0.998, 0.001],
            rgba=[0.1, 0.6, 0.95, 1], joints=[dict(type="free", damping="0.0005")],
        )
        self.visual_objects[0] = BallObject(
            name="VisualSphere", size=[self.radius], joints=None,
            obj_type="visual", rgba=[0.1, 0.6, 0.95, 0.25],
        )
        # Recompose the existing arena/robots with the sphere in place of milk.
        self.model = ManipulationTask(
            mujoco_arena=self.model.mujoco_arena,
            mujoco_robots=[robot.robot_model for robot in self.robots],
            mujoco_objects=self.visual_objects + self.objects,
        )
        self._get_placement_initializer()

    def _get_placement_initializer(self):
        super()._get_placement_initializer()
        half_range = self.bin_size[:2] / 2 - self.spawn_margin
        if np.any(half_range <= self.radius):
            raise ValueError("Sphere radius and spawn_margin leave no room in the source bin")
        sampler = self.placement_initializer.samplers["CollisionObjectSampler"]
        sampler.x_range = [-half_range[0], half_range[0]]
        sampler.y_range = [-half_range[1], half_range[1]]

    def _setup_references(self):
        super()._setup_references()
        self.target_bin_placements[0] = self.target_bin_placements[self.sphere_target_bin_id].copy()
        # Snapshot XML carries its original radius, even if the caller supplied
        # another default. Keep grasp offsets consistent with the loaded model.
        geom = self.obj_geom_id["Sphere"][0]
        self.objects[0].size[0] = self.sim.model.geom_size[geom, 0]

    def _reset_internal(self):
        super()._reset_internal()
        self.sim.forward()
        model, data = self.sim.model, self.sim.data
        radius = self.objects[0].size[0]
        floor = model.body_geomadr[model.body_name2id("bin2")]
        marker = self.obj_body_id["VisualSphere"]
        model.body_pos[marker] = np.r_[
            self.target_bin_placements[0, :2], data.geom_xpos[floor, 2] + model.geom_size[floor, 2] + radius,
        ]
        if not self.deterministic_reset:
            floor = model.body_geomadr[model.body_name2id("bin1")]
            pose = data.get_joint_qpos(self.objects[0].joints[0]).copy()
            pose[2] = data.geom_xpos[floor, 2] + model.geom_size[floor, 2] + radius + 0.001
            data.set_joint_qpos(self.objects[0].joints[0], pose)
        self.sim.forward()

    def not_in_bin(self, obj_pos, bin_id):
        if bin_id == self.object_to_id["sphere"]:
            bin_id = self.sphere_target_bin_id
        return super().not_in_bin(obj_pos, bin_id)

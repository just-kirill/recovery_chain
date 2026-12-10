"""Single-object pick-and-place with upright or side initialization."""

import xml.etree.ElementTree as ET

import numpy as np
from robosuite.environments.manipulation.pick_place import PickPlace
from robosuite.utils.transform_utils import convert_quat, quat_multiply


class PickPlacePose(PickPlace):
    def __init__(self, object_type, initial_pose="upright", bread_scale=1.0, **kwargs):
        if initial_pose not in ("upright", "side"):
            raise ValueError("initial_pose must be 'upright' or 'side'")
        if (isinstance(bread_scale, bool) or not isinstance(bread_scale, (int, float))
                or not np.isfinite(bread_scale) or bread_scale <= 0):
            raise ValueError("bread_scale must be a positive finite length multiplier")
        if object_type != "bread" and bread_scale != 1:
            raise ValueError("bread_scale applies only to the bread task")
        self.bread_scale = bread_scale
        self.initial_pose = initial_pose
        super().__init__(single_object_mode=2, object_type=object_type, **kwargs)

    def _load_model(self):
        super()._load_model()
        if self.bread_scale == 1:
            return
        for obj in (self.objects[self.object_id], self.visual_objects[self.object_id]):
            # Robosuite merges these same mesh elements into the task model.
            mesh = obj.asset.find("mesh")
            scale = np.fromstring(mesh.get("scale", "1 1 1"), sep=" ")
            mesh.set("scale", " ".join(map(str, scale * self.bread_scale)))
            # These sites supply the sampler bounds and the nominal grasp offsets.
            for site in obj.worldbody.findall("./body/site"):
                pos = np.fromstring(site.get("pos"), sep=" ")
                site.set("pos", " ".join(map(str, pos * self.bread_scale)))

    def reset_from_xml_string(self, xml_string):
        if self.object_id == self.object_to_id["bread"]:
            mesh_path = "./asset/mesh[@name='Bread_bread_mesh']"
            saved = ET.fromstring(xml_string).find(mesh_path)
            current = self.model.root.find(mesh_path)
            if saved is None or not np.allclose(
                np.fromstring(saved.get("scale", "1 1 1"), sep=" "),
                np.fromstring(current.get("scale", "1 1 1"), sep=" "),
            ):
                raise ValueError("Snapshot bread size differs from env.bread_scale. "
                                 "Use failures collected at the requested size.")
        return super().reset_from_xml_string(xml_string)

    def _reset_internal(self):
        super()._reset_internal()
        # XML/simulator snapshots carry their own pose. Only change fresh starts.
        if self.deterministic_reset or self.initial_pose == "upright":
            return

        obj = self.objects[self.object_id]
        qpos = self.sim.data.get_joint_qpos(obj.joints[0]).copy()
        # Keep the sampled yaw, then roll 90 degrees about the object's local x
        # so that its original vertical axis lies horizontally.
        roll = np.array([np.sqrt(0.5), 0.0, 0.0, np.sqrt(0.5)])
        qpos[3:] = convert_quat(
            quat_multiply(convert_quat(qpos[3:]), roll), to="wxyz"
        )
        self.sim.data.set_joint_qpos(obj.joints[0], qpos)
        self.sim.forward()

        # Use the actual collision mesh: the asset's upright bottom/top sites
        # do not describe its support height or footprint when lying down.
        model, data = self.sim.model, self.sim.data
        vertices = []
        for geom_id in self.obj_geom_id[obj.name]:
            mesh_id = model.geom_dataid[geom_id]
            start = model.mesh_vertadr[mesh_id]
            count = model.mesh_vertnum[mesh_id]
            rotation = data.geom_xmat[geom_id].reshape(3, 3)
            vertices.append(
                model.mesh_vert[start:start + count] @ rotation.T
                + data.geom_xpos[geom_id]
            )
        offsets = np.concatenate(vertices) - qpos[:3]
        lower, upper = offsets.min(axis=0), offsets.max(axis=0)

        # In Robosuite's bins arena, the first bin1 geom is the horizontal floor.
        floor_id = model.body_geomadr[model.body_name2id("bin1")]
        floor_pos, floor_size = data.geom_xpos[floor_id], model.geom_size[floor_id]
        # Keep the entire rotated footprint 2 cm inside the floor's outer edge,
        # clear of the walls, and start 1 mm above its collision surface.
        xy_low = floor_pos[:2] - floor_size[:2] + 0.02 - lower[:2]
        xy_high = floor_pos[:2] + floor_size[:2] - 0.02 - upper[:2]
        if np.any(xy_low > xy_high):
            raise ValueError(f"The sideways {obj.name} does not fit in the source bin")
        qpos[:2] = np.random.uniform(xy_low, xy_high)
        qpos[2] = floor_pos[2] + floor_size[2] + 0.001 - lower[2]
        self.sim.data.set_joint_qpos(obj.joints[0], qpos)
        self.sim.forward()

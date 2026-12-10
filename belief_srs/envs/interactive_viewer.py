"""Optional native MuJoCo viewer and wall-clock pacing for evaluation."""

import logging
import math
import time

from robosuite.wrappers import Wrapper


logger = logging.getLogger(__name__)


class InteractiveViewerWrapper(Wrapper):
    """Render each control step, including steps inside nominal skill calls.

    The underlying Robosuite environment must have has_renderer=False to avoid
    opening its OpenCV viewer. On macOS, launch with mjpython.
    """

    def __init__(self, env, speed=1.0, start_paused=False):
        super().__init__(env)
        self.speed = float(speed)
        if not math.isfinite(self.speed) or self.speed <= 0:
            raise ValueError("visualization.speed must be a finite number greater than zero")
        self.viewer = None
        self._paused = bool(start_paused)
        self._camera = None
        self._closed = False

    def _on_key(self, key):
        # MuJoCo supplies GLFW key codes, which match ASCII for these keys.
        if key in (32, 80):  # Space or P
            self._paused = not self._paused
            logger.info("Playback %s", "paused" if self._paused else "running")
        elif key in (45, 61):  # - or = / +
            self.speed = max(0.01, min(8.0, self.speed * (0.5 if key == 45 else 2)))
            logger.info("Playback speed: %gx", self.speed)

    def _ensure_viewer(self):
        if self._closed:
            raise RuntimeError("The interactive viewer environment is closed")
        if self.viewer is not None:
            if not self.viewer.is_running():
                raise KeyboardInterrupt("Interactive viewer closed")
            return

        import mujoco
        import mujoco.viewer

        self.viewer = mujoco.viewer.launch_passive(
            self.env.sim.model._model,
            self.env.sim.data._data,
            key_callback=self._on_key,
            show_left_ui=False,
            show_right_ui=False,
        )
        with self.viewer.lock():
            self.viewer.opt.geomgroup[0] = int(self.env.render_collision_mesh)
            self.viewer.opt.geomgroup[1] = int(self.env.render_visual_mesh)
            camera = self.viewer.cam
            camera.type = mujoco.mjtCamera.mjCAMERA_FREE
            if self._camera is None:
                # Start from the model's default free-camera framing.
                mujoco.mjv_defaultFreeCamera(self.env.sim.model._model, camera)
            else:
                lookat, distance, azimuth, elevation = self._camera
                camera.lookat[:] = lookat
                camera.distance = distance
                camera.azimuth = azimuth
                camera.elevation = elevation
        logger.info("Interactive viewer: mouse to orbit/pan/zoom; Space/P to pause; - / + to slow/speed up")

    def render(self, **kwargs):
        self._ensure_viewer()
        self.viewer.sync()
        while self._paused:
            time.sleep(0.01)
            self._ensure_viewer()
            self.viewer.sync()

    def step(self, action, *args, **kwargs):
        # Pause before advancing physics. Never hold the viewer lock while
        # waiting, so camera navigation and key callbacks remain responsive.
        self.render()
        started = time.monotonic()
        with self.viewer.lock():
            result = self.env.step(action, *args, **kwargs)
        self.render()
        # Sleep in wall-clock time; do not change simulation/control timesteps.
        while True:
            remaining = self.env.control_timestep / self.speed - (time.monotonic() - started)
            if remaining <= 0:
                break
            time.sleep(min(0.01, remaining))
            self.render()
        return result

    def _close_viewer(self):
        if self.viewer is not None:
            with self.viewer.lock():
                camera = self.viewer.cam
                self._camera = (
                    camera.lookat.copy(), camera.distance,
                    camera.azimuth, camera.elevation,
                )
            self.viewer.close()
            self.viewer = None

    def reset(self):
        # A hard reset replaces the MuJoCo model/data. Close the old handle
        # before Robosuite frees them; reattach lazily on the next render/step.
        self._close_viewer()
        return self.env.reset()

    def reset_from_xml_string(self, xml_string):
        self._close_viewer()
        return self.env.reset_from_xml_string(xml_string)

    def close(self):
        self._close_viewer()
        self._closed = True
        self.env.close()

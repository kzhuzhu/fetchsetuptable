import onnxruntime as ort
import numpy as np


class FetchExecutor:
    def __init__(self, onnx_path: str):
        self.session = ort.InferenceSession(onnx_path)
        self.input_name = self.session.get_inputs()[0].name

    def run(self, task: str):
        if task.lower() != "set up the table":
            raise ValueError("Unsupported task")

        actions = []

        # Step sequence = pick & place
        actions.append(self._idle())
        actions.append(self._move_forward())
        actions.append(self._close_gripper())
        actions.append(self._move_to_target())
        actions.append(self._open_gripper())

        return actions

    def _infer(self):
        dummy_obs = np.zeros((1, self.session.get_inputs()[0].shape[1]), dtype=np.float32)
        output = self.session.run(None, {self.input_name: dummy_obs})
        return output[0][0]

    def _idle(self):
        return np.zeros(13, dtype=np.float32)

    def _move_forward(self):
        a = np.zeros(13, dtype=np.float32)
        a[11] = 0.5
        return a

    def _close_gripper(self):
        a = np.zeros(13, dtype=np.float32)
        a[7] = -1.0
        return a

    def _move_to_target(self):
        a = np.zeros(13, dtype=np.float32)
        a[11] = -0.5
        return a

    def _open_gripper(self):
        a = np.zeros(13, dtype=np.float32)
        a[7] = 1.0
        return a

import numpy as np


class ObservationBuilder:
    def __init__(self, num_apples=4):
        # 1 = apple on Table A, 0 = already moved
        self.apple_flags = np.ones(num_apples, dtype=np.float32)

    def build(self):
        """
        Build observation tensor: (1, state_dim)
        """
        robot_state = np.zeros(10, dtype=np.float32)
        obs = np.concatenate([robot_state, self.apple_flags])
        return obs.reshape(1, -1)

    def get_clutter_flags(self):
        return self.apple_flags.copy()

    def apply_actions(self, actions):
        """
        Each episode removes exactly one apple
        """
        for i in range(len(self.apple_flags)):
            if self.apple_flags[i] == 1:
                self.apple_flags[i] = 0
                break

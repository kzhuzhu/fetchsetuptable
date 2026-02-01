import onnxruntime as ort
import numpy as np

session = ort.InferenceSession("policy.onnx")

# ===== INPUT =====
inputs = session.get_inputs()
print("=== INPUTS ===")
for inp in inputs:
    print("Name :", inp.name)
    print("Shape:", inp.shape)
    print("Type :", inp.type)

# ===== OUTPUT =====
outputs = session.get_outputs()
print("\n=== OUTPUTS ===")
for out in outputs:
    print("Name :", out.name)
    print("Shape:", out.shape)
    print("Type :", out.type)

# ===== DRY RUN =====
state_dim = inputs[0].shape[1]
dummy_obs = np.zeros((1, state_dim), dtype=np.float32)

action = session.run(None, {inputs[0].name: dummy_obs})[0]

print("\n=== INFERENCE TEST ===")
print("Action shape:", action.shape)
print("Action values:", action)
print("Min:", action.min(), "Max:", action.max())

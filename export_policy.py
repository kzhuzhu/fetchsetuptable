import torch
import torch.nn as nn


STATE_DIM = 30
ACTION_DIM = 13


class SimpleFetchPolicy(nn.Module):
    def __init__(self):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(STATE_DIM, 64),
            nn.ReLU(),
            nn.Linear(64, 64),
            nn.ReLU(),
            nn.Linear(64, ACTION_DIM),
            nn.Tanh()  # output normalized [-1, 1]
        )

    def forward(self, x):
        return self.net(x)


def main():
    model = SimpleFetchPolicy()
    model.eval()

    dummy_input = torch.zeros(1, STATE_DIM)

    torch.onnx.export(
        model,
        dummy_input,
        "policy.onnx",
        export_params=True,
        opset_version=11,
        do_constant_folding=True,
        input_names=["observation"],
        output_names=["action"],
        dynamic_axes={
            "observation": {0: "batch_size"},
            "action": {0: "batch_size"},
        },
    )

    print("policy.onnx exported successfully")


if __name__ == "__main__":
    main()

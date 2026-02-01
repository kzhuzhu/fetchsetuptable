from executor import FetchExecutor
from obs_builder import ObservationBuilder


def main():
    executor = FetchExecutor("policy.onnx")
    obs_builder = ObservationBuilder()

    episode = 0

    while True:
        episode += 1
        print(f"\n=== EPISODE {episode} ===")

        obs = obs_builder.build()
        flags = obs_builder.get_clutter_flags()

        print("Observation clutter flags:", flags)

        if flags.sum() == 0:
            print("Task finished.")
            break

        actions = executor.run("set up the table")
        obs_builder.apply_actions(actions)

        for i, act in enumerate(actions):
            print(f"Step {i + 1}: {act}")


if __name__ == "__main__":
    main()

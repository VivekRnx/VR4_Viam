# Policy workflow

A skill connects a catalog object, an exact training task, a policy service, and its controller. The contract lives in [config/skills.yaml](../config/skills.yaml).

1. Record demonstrations from a consistent home pose. Keep the task string and camera view consistent with the deployed controller.
2. Review demonstrations and build a Viam sequence dataset from accepted episodes. Use your own dataset ID.
3. Train ACT for an individual object or a task-conditioned SmolVLA policy. See [training notes](TRAINING_PLAN.md).
4. Deploy the model as a Viam ML package and configure its policy/controller services. The [example fragment](../config/viam/policy-and-controller.json) contains placeholders, not a working deployment.
5. Update the skill's policy, controller, camera target/view, attempt limits, and time budget. Readiness reports missing or unavailable services; it never automatically substitutes another object's policy.
6. Run `python -m orchestrator readiness` before supervised physical validation.

ACT does not use task text to distinguish objects. SmolVLA conditions on task text. Keep the gripper normalization, frame rate, image preprocessing, and joint ordering identical between training and inference.

Robot credentials belong in `.env`. Dataset IDs, organization IDs, and training container settings must come from your deployment rather than shared source files.

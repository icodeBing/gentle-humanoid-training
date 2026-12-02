"""Fail before loading normalizers/weights with a different SETTLE input layout."""


def validate_settle_checkpoint(task, checkpoint):
    if not checkpoint or task.get("name") != "G1SETTLE":
        return
    saved_task = checkpoint.get("cfg", {}).get("task", {})
    if not saved_task:
        raise ValueError("SETTLE checkpoint has no saved task/observation configuration.")
    for group in ("policy", "priv", "priv_critic"):
        current = task["observation"][group]
        saved = saved_task.get("observation", {}).get(group, {})
        # Order and history samples determine the flat tensor's semantics.
        def layout(terms):
            return [(name, tuple(params.get("history_steps", ())), params.get("steps"))
                    for name, params in terms.items()]
        if layout(current) != layout(saved):
            raise ValueError(
                f"SETTLE checkpoint observation layout differs in {group!r}. "
                "The student-without-root-velocity version requires a new "
                "teacher -> adapt -> finetune pipeline. Replay old checkpoints "
                "with their saved cfg.yaml; do not reuse old normalizers/weights."
            )

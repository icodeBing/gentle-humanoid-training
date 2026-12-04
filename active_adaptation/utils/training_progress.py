"""Rollout-boundary progress for additional-budget training/resume."""


def training_start(saved, resume, phase, initial_progress=0.0):
    if not resume:
        if not 0 <= initial_progress <= 1:
            raise ValueError("warm_start_progress must be between zero and one")
        return {"iterations_completed": 0, "env_frames": 0, "progress": float(initial_progress), "phase": phase}
    if not saved or saved.get("phase") != phase:
        raise ValueError("Resume requires training_state from the same phase; use resume=false for legacy weights")
    if not 0 <= saved["progress"] <= 1:
        raise ValueError("Invalid saved training progress")
    return dict(saved)


def scheduled_progress(start, completed, iterations):
    if iterations <= 0 or not 0 <= completed <= iterations:
        raise ValueError("Invalid additional training budget")
    # Extending a completed run keeps the curriculum/entropy at its endpoint.
    return start["progress"] + (1 - start["progress"]) * completed / iterations

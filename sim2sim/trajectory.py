"""Horizontal pelvis-link trajectory and distance since the last reset."""
import numpy as np


class RootTrajectory:
    def __init__(self, position, max_points=500, spacing=.01):
        if max_points < 3 or spacing <= 0:
            raise ValueError('Trajectory needs at least 3 points and positive spacing')
        self.origin = np.asarray(position, dtype=float)[:2].copy()
        self.current = self.origin.copy()
        self.path_length = 0.
        self.points = [self.origin.copy()]
        self.max_points, self.spacing = max_points, spacing

    def update(self, position):
        xy = np.asarray(position, dtype=float)[:2]
        # Measure every control step, independently of display downsampling.
        self.path_length += float(np.linalg.norm(xy - self.current))
        self.current = xy.copy()
        if np.linalg.norm(xy - self.points[-1]) >= self.spacing:
            self.points.append(xy.copy())
            if len(self.points) > self.max_points:
                self.points = self.points[::2]
                self.spacing *= 2

    @property
    def delta(self):
        return self.current - self.origin

    @property
    def displacement(self):
        return float(np.linalg.norm(self.delta))

    def display_points(self):
        return np.asarray([*self.points, self.current])

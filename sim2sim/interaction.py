"""Window-controlled constant world force, applied at the chosen body's COM."""
import numpy as np


class ConstantForce:
    def __init__(self, bodies):
        self.bodies = list(bodies)
        self.body = 'left_hand_mimic'
        self.magnitude = 10.
        self.direction = np.array([1., 0., 0.])
        self.active = False
        self.message = ''

    def handle_key(self, key, selected=None):
        if key == ord('F'):
            self.active = not self.active
        elif key == ord('0'):
            self.active = False
        elif key == ord('B'):
            index = self.bodies.index(self.body) if self.body in self.bodies else -1
            self.body = self.bodies[(index + 1) % len(self.bodies)]
        elif key == ord('J'):
            if not selected:
                self.message = 'Double-click a link first, then J'
                return True
            self.body = selected
        elif key in map(ord, '1234'):
            self.magnitude = {ord('1'): 5., ord('2'): 10., ord('3'): 15., ord('4'): 25.}[key]
        elif key in (ord('U'), ord('I')):
            self.magnitude = float(np.clip(self.magnitude + (1 if key == ord('I') else -1), 0, 60))
        elif key in map(ord, 'XYZ'):
            self.direction = np.eye(3)['XYZ'.index(chr(key))]
        elif key == ord('V'):
            self.direction *= -1
        else:
            return False
        self.message = ''
        return True

    @property
    def force(self):
        return self.direction * self.magnitude if self.active else np.zeros(3)

    def apply(self, model, data):
        if self.active:
            data.xfrc_applied[model.body(self.body).id, :3] += self.force

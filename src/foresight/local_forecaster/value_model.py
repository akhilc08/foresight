"""Learned leaf value: P(we win | engine state), trained by train_value.py. Symmetrised over side swap."""
import os, pickle
import numpy as np
import poke_engine as pe
import value_feats as VF

HERE = os.path.dirname(os.path.abspath(__file__))
_M = {}


def flip(s):
    return pe.State(side_one=s.side_two, side_two=s.side_one, weather=s.weather, weather_turns_remaining=s.weather_turns_remaining,
                    terrain=s.terrain, terrain_turns_remaining=s.terrain_turns_remaining, trick_room=s.trick_room,
                    trick_room_turns_remaining=s.trick_room_turns_remaining)


class Value:
    def __init__(self, path):
        d = pickle.load(open(path, "rb"))
        self.m, self.T, self.sym = d["model"], d.get("T", 1.0), d.get("sym", True)

    def _p(self, X):
        p = np.clip(self.m.predict_proba(X)[:, 1], 1e-4, 1 - 1e-4)
        z = np.log(p / (1 - p)) / self.T
        return 1 / (1 + np.exp(-z))

    def predict(self, states):
        X = VF.batch(states)
        p = self._p(X)
        if self.sym:
            p = 0.5 * (p + 1 - self._p(VF.batch([flip(s) for s in states])))
        return p


def get(name):
    if name not in _M:
        _M[name] = Value(os.path.join(HERE, "ckpt", name))
    return _M[name]

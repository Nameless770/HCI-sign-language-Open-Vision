"""Train a classifier on the ready-made dataset.csv and save it to model.pkl."""
import pickle

import numpy as np
from sklearn.ensemble import RandomForestClassifier

from hands import model_input

data = np.loadtxt("dataset.csv", delimiter=",", dtype=str)   # person, letter, 42 numbers
person, y, X = data[:, 0], data[:, 1], model_input(data[:, 2:].astype(np.float32))
model = RandomForestClassifier(n_estimators=200, random_state=0, n_jobs=-1)

print(f"Training on {len(y)} samples...", flush=True)
model.fit(X, y).n_jobs = 1    # one frame at a time is faster without extra threads
with open("model.pkl", "wb") as f:
    pickle.dump(model, f)
print("Saved model.pkl, you can run interpret.py now")

print("Testing on people left out of training (a few minutes, Ctrl+C to skip)...", flush=True)
model.n_jobs = -1
scores = []
for p in sorted({p for p in person if p.startswith("P")}, key=lambda p: int(p[1:])):
    test = person == p
    scores.append(model.fit(X[~test], y[~test]).score(X[test], y[test]))
    print(f"  {p}: {scores[-1]:.1%}", flush=True)
print(f"Average accuracy on a person it never saw: {np.mean(scores):.1%}")

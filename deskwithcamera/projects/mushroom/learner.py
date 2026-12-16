"""Learning in the background + classifying single cards (used by the Classification module).

    learner = Learner()
    learner.start(images, labels, model_id)      # runs in a thread, the screen keeps animating
    learner.state                                # "idle" | "training" | "ready" | "error"
    side, confidence = learner.classify(card_image)    # side: "+" (positive) or "-" (negative), confidence 0.5 .. 1.0

Labels are the class names on disk: "poisonous" = positive (+), "safe" = negative (-).
If the chosen model cannot be loaded (e.g. PyTorch is missing for model 2) model 1 is used instead.
"""
import math
import threading
import traceback

from projects.mushroom.models import get_model

FALLBACK_MODEL_ID = 1
from projects.mushroom import settings as cfg

AUGMENT_COPIES = cfg.AUGMENT_COPIES   # extra changed copies per teaching card: set in settings.py (0 = none)


class Learner:
    def __init__(self):
        self.model = None
        self.model_id = None
        self.state = "idle"
        self.error = ""
        self.note = ""                  # e.g. "model 2 not available, using model 1"
        self._thread = None
        self.last_score = 0.0
        self.debug_dir = None           # set by the module: where the training picture (train_check.png) is saved

    def start(self, images, labels, model_id):
        self.state, self.error, self.note = "training", "", ""
        self._thread = threading.Thread(target=self._run, args=(list(images), list(labels), model_id), daemon=True)
        self._thread.start()

    def _run(self, images, labels, model_id):
        try:
            try:
                model = get_model(model_id)
                model.fit(images, labels, augment=AUGMENT_COPIES if len(images) <= 24 else AUGMENT_COPIES // 2)
                used = model_id
            except Exception:                                  # PyTorch / weights missing ...
                if model_id == FALLBACK_MODEL_ID:
                    raise
                traceback.print_exc()
                model = get_model(FALLBACK_MODEL_ID)
                model.fit(images, labels)
                used = FALLBACK_MODEL_ID
                self.note = f"Model {model_id} is not available: using model {FALLBACK_MODEL_ID}"
            self.model, self.model_id = model, used
            self.state = "ready"
            if self.debug_dir is not None:
                self._check(model, images, labels)
        except Exception as e:
            traceback.print_exc()
            self.error = f"{type(e).__name__}: {e}"
            self.state = "error"

    def classify(self, card_image):
        """-> ("+" or "-", confidence in 0.5 .. 1.0). Needs state == "ready"."""
        label, score = self.model.predict(card_image)
        self.last_score = float(score)                      # (raw model score: > 0 = positive; for the console log)
        return ("+" if score > 0 else "-"), 1.0 / (1.0 + math.exp(-abs(score)))

    def _check(self, model, images, labels):
        """What the model thinks of its OWN teaching cards, and of each one when it is left out: console lines + train_check.png.
        (Left out = learned from the other cards only: how a NEW card would fare.) Never stops the program."""
        try:
            import cv2
            import numpy as np
            X = np.array([model.features(im) for im in images])
            y = np.array([1 if l == "poisonous" else 0 for l in labels])
            own = [float(model.clf.decision_function(x.reshape(1, -1))[0]) for x in X]
            loo = []
            for i in range(len(X)):
                keep = np.arange(len(X)) != i
                if len(set(y[keep])) < 2:
                    loo.append(float("nan"))
                    continue
                clf = model.make_classifier().fit(X[keep], y[keep])
                loo.append(float(clf.decision_function(X[i].reshape(1, -1))[0]))
            right = sum(1 for v, t in zip(loo, y) if v == v and (v > 0) == bool(t))
            print(f"[learn] check: own cards {sum(1 for v, t in zip(own, y) if (v > 0) == bool(t))}/{len(y)} right, "
                  f"each card left out {right}/{len(y)} right (this is how new cards fare)")
            print("[learn] teaching cards (label: own score / left-out score): " + ", ".join(
                f"{'+' if t else '-'}{i + 1}: {o:+.1f}/{l:+.1f}" for i, (t, o, l) in enumerate(zip(y, own, loo))))
            cmp_ = []
            for mid in (1, 2, 3):                                  # the same check for every model: which one copes best with these cards?
                try:
                    m = model if mid == model.id else get_model(mid)
                    Xm = X if mid == model.id else np.array([m.features(im) for im in images])
                    ok = 0
                    for i in range(len(Xm)):
                        keep = np.arange(len(Xm)) != i
                        if len(set(y[keep])) < 2:
                            continue
                        v = float(m.make_classifier().fit(Xm[keep], y[keep]).decision_function(Xm[i].reshape(1, -1))[0])
                        ok += int((v > 0) == bool(y[i]))
                    cmp_.append(f"model {mid}: {ok}/{len(y)}")
                except Exception:
                    cmp_.append(f"model {mid}: n/a")
            print("[learn] new-card check of every model (each card left out): " + ", ".join(cmp_) + f"   (in use: model {model.id})")
            tiles = []
            for i, im in enumerate(images):
                t = cv2.resize(im, (160, 160), interpolation=cv2.INTER_AREA)
                col = (60, 60, 230) if y[i] else (230, 140, 40)
                t = cv2.copyMakeBorder(t, 6, 34, 6, 6, cv2.BORDER_CONSTANT, value=col)
                cv2.putText(t, f"{'+' if y[i] else '-'}{i + 1} own {own[i]:+.1f} out {loo[i]:+.1f}", (6, t.shape[0] - 10),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.45, (255, 255, 255), 1, cv2.LINE_AA)
                tiles.append(t)
            cols = 6
            while len(tiles) % cols:
                tiles.append(np.zeros_like(tiles[0]))
            rows = [np.hstack(tiles[r:r + cols]) for r in range(0, len(tiles), cols)]
            self.debug_dir.mkdir(parents=True, exist_ok=True)
            cv2.imwrite(str(self.debug_dir / "train_check.png"), np.vstack(rows))
            print("[learn] teaching cards saved: data/debug/train_check.png (red = positive, blue = negative)")
        except Exception:
            traceback.print_exc()

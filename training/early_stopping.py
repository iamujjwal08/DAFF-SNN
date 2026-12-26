class EarlyStopping:
    """Maximise a validation score."""

    def __init__(self, patience: int):
        self.patience, self.best, self.bad = patience, float("-inf"), 0

    def step(self, score: float) -> bool:
        """Return True if this is a new best."""
        if score > self.best:
            self.best, self.bad = score, 0
            return True
        self.bad += 1
        return False

    @property
    def stop(self) -> bool:
        return self.bad >= self.patience

    def state(self):
        return dict(best=self.best, bad=self.bad)

    def load(self, s):
        self.best, self.bad = s["best"], s["bad"]

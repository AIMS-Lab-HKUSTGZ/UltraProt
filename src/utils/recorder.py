import numpy as np


class AverageMeter(object):
    """Calculate and store average and current values."""

    def __init__(self, length=0):
        """Initialize average meter."""
        self.length = length
        self.reset()

    def reset(self):
        """Reset meter values."""
        if self.length > 0:
            self.history = []
        else:
            self.count = 0
            self.sum = 0.0
        self.val = 0.0
        self.avg = 0.0

    def update(self, val, num=1):
        """Update meter values."""
        if self.length > 0:
            # currently assert num==1 to avoid bad usage; refine if explicit multi-sample updates are needed
            assert num == 1
            self.history.append(val)
            if len(self.history) > self.length:
                del self.history[0]

            self.val = self.history[-1]
            self.avg = np.mean(self.history)
        else:
            self.val = val
            self.sum += val * num
            self.count += num
            self.avg = self.sum / self.count


class Recorder:
    """Recorder for tracking and logging training metrics."""
    def __init__(self, name, log, prog_bar=False):
        """Initialize recorder."""
        self.name = name
        self.log = log
        self.prog_bar = prog_bar
        self.total_value = AverageMeter()

    def __call__(self, value):
        """Record value (only update average, don't log immediately)."""
        self.total_value.update(value)

    def log_metrics(self):
        """Log metrics (average value)."""
        result = self.total_value.avg
        self.total_value.reset()
        self.log(f'{self.name}', result, on_step=True, on_epoch=False, prog_bar=self.prog_bar, logger=True, rank_zero_only=True)
        return f',{self.name}: {result:.3f}'
        
        
from collections import deque
import numpy as np
from helpers.utils import get_logger

logger = get_logger(__name__)

class ReplayBuffer:
    """Fixed-capacity i.i.d. replay of transitions in insertion order."""

    def __init__(self, capacity, rng):
        """
        :param rng: a random.Random instance owning this buffer's
            sampling randomness.
        """
        self.items = deque(maxlen=capacity)
        self.rng = rng
        # Cache the deque as a list for repeated sampling; invalidate on add().
        self._items_cache = None

    def add(self, *transition):
        self.items.append(tuple(np.array(value, copy=True) for value in transition))
        self._items_cache = None

    def sample(self, batch_size):
        logger.function("ReplayBuffer.sample start: batch_size=%d", batch_size)
        # List indexing avoids repeated linear-time deque lookups.
        if self._items_cache is None:
            self._items_cache = list(self.items)
        samples = self.rng.sample(self._items_cache, batch_size)
        result = tuple(np.stack(values) for values in zip(*samples))
        logger.debug("ReplayBuffer.sample: field shapes=%s", [v.shape for v in result])
        logger.function("ReplayBuffer.sample end")
        return result

    def __len__(self):
        return len(self.items)

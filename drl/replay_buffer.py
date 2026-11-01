from collections import deque
import numpy as np
from helpers.utils import get_logger

logger = get_logger(__name__)

class ReplayBuffer:
    """Fixed-capacity replay of transitions in insertion order.

    Sampling returns individual transitions or adjacent windows. gap_before
    flags are stored separately; sampling and recent() do not filter on them.
    """

    def __init__(self, capacity, rng, sequence_length=None):
        """
        :param rng: a random.Random instance owning this buffer's
            sampling randomness.
        :param sequence_length: if given, sample() returns length-T
            contiguous windows (T = sequence_length) instead of single
            transitions.
        """
        self.items = deque(maxlen=capacity)
        self.gaps = deque(maxlen=capacity)
        self.rng = rng
        self.sequence_length = sequence_length
        # Cache the deque as a list for repeated sampling; invalidate on add().
        self._items_cache = None

    def add(self, *transition, gap_before=False):
        self.items.append(tuple(np.array(value, copy=True) for value in transition))
        self.gaps.append(bool(gap_before))
        self._items_cache = None

    def sample(self, batch_size):
        logger.function("ReplayBuffer.sample start: batch_size=%d sequence_length=%s",
                        batch_size, self.sequence_length)
        if self.sequence_length is None:
            # List indexing avoids repeated linear-time deque lookups.
            if self._items_cache is None:
                self._items_cache = list(self.items)
            samples = self.rng.sample(self._items_cache, batch_size)
            result = tuple(np.stack(values) for values in zip(*samples))
            logger.debug("ReplayBuffer.sample: i.i.d. sample, field shapes=%s",
                        [v.shape for v in result])
            logger.function("ReplayBuffer.sample end")
            return result

        # Sample distinct window start positions without replacement.
        if self._items_cache is None:
            self._items_cache = list(self.items)
        items = self._items_cache
        max_start = len(items) - self.sequence_length
        starts = self.rng.sample(range(max_start + 1), batch_size)
        windows = [items[start:start + self.sequence_length] for start in starts]
        logger.debug("ReplayBuffer.sample: buffer_len=%d max_start=%d", len(items), max_start)

        # Per window: T transitions -> per-field [T, *field_shape] arrays.
        windows_by_field = [[np.stack(field) for field in zip(*window)] for window in windows]

        # Across the batch: per field, [batch, T, *field_shape].
        num_fields = len(windows_by_field[0])
        result = tuple(np.stack([window[field] for window in windows_by_field])
                       for field in range(num_fields))
        logger.debug("ReplayBuffer.sample: windowed sample, field shapes=%s", [v.shape for v in result])
        logger.function("ReplayBuffer.sample end")
        
        return result

    def recent(self, n):
        """Return observations from the last n stored transitions.

        For n=0, return shape [0, feature_dim], or [0, 0] if the buffer is empty.
        """
        if n == 0:
            feature_dim = self.items[0][0].shape[0] if self.items else 0
            return np.zeros((0, feature_dim))
        return np.stack([item[0] for item in list(self.items)[-n:]])

    def __len__(self):
        return len(self.items)

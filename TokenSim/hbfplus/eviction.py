"""Eviction orders for the store's host-memory and flash tiers.

Flow stage: KV store and flash tier. LRU, FIFO, LFU, MRU, FILO, ARC and S3-FIFO;
a policy owns only the order, and the store owns capacity and timing.
"""

from __future__ import annotations

import heapq
from collections import OrderedDict
from typing import Callable, Hashable, Iterable

Key = Hashable
CanEvict = Callable[[Key], bool]


class EvictionPolicy:
    """Order of resident keys; ``victim`` skips keys the store cannot drop yet."""

    name = "base"

    def __init__(self, capacity: int):
        self.capacity = max(1, int(capacity))

    def insert(self, key: Key) -> None:
        """A new key became resident."""
        raise NotImplementedError

    def access(self, key: Key) -> None:
        """A resident key was read or rewritten."""
        raise NotImplementedError

    def remove(self, key: Key) -> None:
        """The store dropped a key for its own reasons (not a policy victim)."""
        raise NotImplementedError

    def victim(self, can_evict: CanEvict) -> Key | None:
        """Choose, forget and return the next key to evict, or None."""
        raise NotImplementedError

    def __contains__(self, key: Key) -> bool:
        raise NotImplementedError

    def __len__(self) -> int:
        raise NotImplementedError


def _first(keys: Iterable[Key], can_evict: CanEvict) -> Key | None:
    """The first key the store can evict, or None."""
    for key in keys:
        if can_evict(key):
            return key
    return None


class _OrderedPolicy(EvictionPolicy):
    """One ordered list; flags choose whether hits reorder and which end is evicted.

    SGLang's radix-cache priority functions (sglang@aa1fb70, evict_policy.py).
    """

    refresh_on_access = True
    evict_newest = False

    def __init__(self, capacity: int):
        super().__init__(capacity)
        self._order: OrderedDict[Key, None] = OrderedDict()

    def insert(self, key):
        self._order[key] = None
        self._order.move_to_end(key)

    def access(self, key):
        if self.refresh_on_access and key in self._order:
            self._order.move_to_end(key)

    def remove(self, key):
        self._order.pop(key, None)

    def victim(self, can_evict):
        keys = reversed(self._order) if self.evict_newest else iter(self._order)
        key = _first(keys, can_evict)
        if key is not None:
            del self._order[key]
        return key

    def __contains__(self, key):
        return key in self._order

    def __len__(self):
        return len(self._order)


class LRUPolicy(_OrderedPolicy):
    """SGLang ``LRUStrategy``: evict the least recently accessed key."""

    name = "lru"


class FIFOPolicy(_OrderedPolicy):
    """SGLang ``FIFOStrategy``: evict the oldest insertion; hits do not reorder."""

    name = "fifo"
    refresh_on_access = False


class MRUPolicy(_OrderedPolicy):
    """SGLang ``MRUStrategy``: evict the most recently accessed key."""

    name = "mru"
    evict_newest = True


class FILOPolicy(_OrderedPolicy):
    """SGLang ``FILOStrategy``: evict the newest insertion."""

    name = "filo"
    refresh_on_access = False
    evict_newest = True


class LFUPolicy(EvictionPolicy):
    """SGLang ``LFUStrategy``: evict the smallest (hit count, last access).

    A heap with lazy invalidation keeps each operation logarithmic.
    """

    name = "lfu"

    def __init__(self, capacity: int):
        super().__init__(capacity)
        self._state: dict[Key, tuple[int, int]] = {}
        self._heap: list[tuple[int, int, int, Key]] = []
        self._clock = 0
        self._tiebreak = 0

    def _push(self, key, hits):
        self._clock += 1
        self._tiebreak += 1
        self._state[key] = (hits, self._clock)
        heapq.heappush(self._heap, (hits, self._clock, self._tiebreak, key))

    def insert(self, key):
        self._push(key, 0)

    def access(self, key):
        state = self._state.get(key)
        if state is not None:
            self._push(key, state[0] + 1)

    def remove(self, key):
        self._state.pop(key, None)

    def victim(self, can_evict):
        skipped = []
        chosen = None
        while self._heap:
            hits, clock, tiebreak, key = heapq.heappop(self._heap)
            if self._state.get(key) != (hits, clock):
                continue  # stale entry
            if can_evict(key):
                chosen = key
                del self._state[key]
                break
            skipped.append((hits, clock, tiebreak, key))
        for entry in skipped:
            heapq.heappush(self._heap, entry)
        if len(self._heap) > 4 * len(self._state) + 1024:
            self._heap = [
                entry
                for entry in self._heap
                if self._state.get(entry[3]) == (entry[0], entry[1])
            ]
            heapq.heapify(self._heap)
        return chosen

    def __contains__(self, key):
        return key in self._state

    def __len__(self):
        return len(self._state)


class ARCPolicy(EvictionPolicy):
    """Adaptive Replacement Cache: T1/T2 lists, B1/B2 ghosts, adaptive ``target_t1``.

    Ghost hits enter T2 (Megiddo and Modha, FAST 2003); the rest follows vLLM@6d779a4.
    """

    name = "arc"

    def __init__(self, capacity: int):
        super().__init__(capacity)
        self.target_t1 = 0.0
        self.t1: OrderedDict[Key, None] = OrderedDict()
        self.t2: OrderedDict[Key, None] = OrderedDict()
        self.b1: OrderedDict[Key, None] = OrderedDict()
        self.b2: OrderedDict[Key, None] = OrderedDict()

    def insert(self, key):
        """A ghost hit adapts ``target_t1`` and enters T2; a new key enters T1."""
        if key in self.b1:
            delta = max(1.0, len(self.b2) / len(self.b1))
            self.target_t1 = min(self.target_t1 + delta, self.capacity)
            del self.b1[key]
            self.t2[key] = None  # a ghost hit is a second access
            return
        if key in self.b2:
            delta = max(1.0, len(self.b1) / len(self.b2))
            self.target_t1 = max(self.target_t1 - delta, 0.0)
            del self.b2[key]
            self.t2[key] = None
            return
        self.t1[key] = None

    def access(self, key):
        if key in self.t1:
            del self.t1[key]
            self.t2[key] = None
        elif key in self.t2:
            self.t2.move_to_end(key)

    def remove(self, key):
        if self.t1.pop(key, 0) is None:
            return
        self.t2.pop(key, None)

    def victim(self, can_evict):
        """Evict T1's oldest once T1 reaches ``target_t1``, else T2's; keep a ghost."""
        from_t1 = len(self.t1) >= max(1, int(self.target_t1))
        order = (self.t1, self.t2) if from_t1 else (self.t2, self.t1)
        for source in order:
            key = _first(source, can_evict)
            if key is None:
                continue
            del source[key]
            ghost = self.b1 if source is self.t1 else self.b2
            ghost[key] = None
            for queue in (self.b1, self.b2):
                while len(queue) > self.capacity:
                    queue.popitem(last=False)
            return key
        return None

    def __contains__(self, key):
        return key in self.t1 or key in self.t2

    def __len__(self):
        return len(self.t1) + len(self.t2)


class S3FIFOPolicy(EvictionPolicy):
    """S3-FIFO: 10% small FIFO, 90% ghost, main FIFO with a 2-bit clock.

    Follows ``S3FIFO.c`` of Yang et al., SOSP 2023 (Thesys-lab/sosp23-s3fifo@6bc49d9).
    """

    name = "s3fifo"
    small_ratio = 0.10
    ghost_ratio = 0.90
    move_to_main_threshold = 2

    def __init__(self, capacity: int):
        super().__init__(capacity)
        self.small_capacity = max(1, int(self.capacity * self.small_ratio))
        self.main_capacity = max(1, self.capacity - self.small_capacity)
        self.ghost_capacity = max(1, int(self.capacity * self.ghost_ratio))
        self.small: OrderedDict[Key, None] = OrderedDict()
        self.main: OrderedDict[Key, None] = OrderedDict()
        self.ghost: OrderedDict[Key, None] = OrderedDict()
        self.freq: dict[Key, int] = {}

    def insert(self, key):
        self.freq[key] = 0
        if key in self.ghost:
            del self.ghost[key]
            self.main[key] = None
        else:
            self.small[key] = None

    def access(self, key):
        if key in self.freq:
            self.freq[key] = min(self.freq[key] + 1, 3)

    def remove(self, key):
        if key in self.freq:
            del self.freq[key]
            self.small.pop(key, None)
            self.main.pop(key, None)

    def _evict_small(self, can_evict):
        """Evict from small, promoting frequent keys to main; pinned keys rotate."""
        for _ in range(len(self.small)):
            key = next(iter(self.small))
            if not can_evict(key):
                self.small.move_to_end(key)
                continue
            del self.small[key]
            if self.freq[key] >= self.move_to_main_threshold:
                # The sosp23 S3FIFO.c re-inserts the object into main as a new entry,
                # so its clock frequency starts again at 0.
                self.main[key] = None
                self.freq[key] = 0
                continue
            del self.freq[key]
            self.ghost[key] = None
            while len(self.ghost) > self.ghost_capacity:
                self.ghost.popitem(last=False)
            return key
        return None

    def _evict_main(self, can_evict):
        """Evict from main, reinserting keys with frequency >= 1 one step lower."""
        # Frequencies are capped at 3, so 4 x len(main) visits reach a key at zero.
        for _ in range(4 * len(self.main) + 1):
            if not self.main:
                return None
            key = next(iter(self.main))
            if not can_evict(key):
                self.main.move_to_end(key)
                continue
            freq = self.freq[key]
            if freq >= 1:
                self.main.move_to_end(key)
                self.freq[key] = min(freq, 3) - 1
                continue
            del self.main[key]
            del self.freq[key]
            return key
        return None

    def victim(self, can_evict):
        """Evict from main when it is over its share or small is empty."""
        if len(self.main) > self.main_capacity or not self.small:
            key = self._evict_main(can_evict)
            return key if key is not None else self._evict_small(can_evict)
        key = self._evict_small(can_evict)
        return key if key is not None else self._evict_main(can_evict)

    def __contains__(self, key):
        return key in self.freq

    def __len__(self):
        return len(self.freq)


EVICTION_POLICIES: dict[str, type[EvictionPolicy]] = {
    cls.name: cls
    for cls in (
        LRUPolicy,
        FIFOPolicy,
        LFUPolicy,
        MRUPolicy,
        FILOPolicy,
        ARCPolicy,
        S3FIFOPolicy,
    )
}


def make_eviction_policy(name: str, capacity: int) -> EvictionPolicy:
    """Build a policy by name; ``none`` is handled by the store (never evict)."""
    try:
        return EVICTION_POLICIES[name](capacity)
    except KeyError:
        raise ValueError(
            f"unknown eviction policy {name!r}; expected one of "
            f"{sorted(EVICTION_POLICIES)}"
        ) from None

"""Per-plane program and erase bookings of a flash tier (hbf-plus).

HBFSim (MBZUAI, github.com/FlashLabAE/HBFSim at 8ab183c) runs every NAND
array operation on one plane. A page program and a block erase each hold
their plane as a non-preemptible full-plane window
(``schedule_buffered_program_page`` and ``schedule_erase_block`` in
``src/host/hbf_controller.cpp``, lines 10400-10456 and 10523-10571), and a
read's sense moves past every such window already booked on its plane
(lines 10023-10034). The channel only carries a page's bytes for about
43 ns (lines 10135-10140), so the plane is the resource a read waits for.

HBFSim stripes data pages over stacks (``stack_for_lpn``, line 6135) and
gives each page the next plane of its stack in turn (``choose_allocation_plane``
and ``stack_local_plane``, lines 8758-8765 and 6173-6183). Here a key's pages
take the next planes of its group's round-robin cursor, so consecutive pages
land on consecutive planes. A block's first page erases it first
(``prepare_program`` in ``src/physical/hbf/hbf_device.cpp``, lines 223-242,
and the auto-erase at ``hbf_controller.cpp`` lines 10267-10278).
"""

from __future__ import annotations

import numpy as np


class FlashPlanes:
    """Program and erase windows booked on each plane of a tier.

    ``groups`` splits the planes into equal groups that each stripe their own
    keys (``gc_unit: block``); one group stripes over every plane.
    ``program_s`` and ``erase_s`` are the page-program and block-erase times;
    an ``erase_s`` of 0 books no erases.
    """

    def __init__(self, planes, groups, pages_per_block, page_bytes, program_s, erase_s):
        self.groups = max(1, int(groups))
        self.width = max(1, int(planes) // self.groups)
        self.planes = self.groups * self.width
        self.pages_per_block = max(1, int(pages_per_block))
        self.page_bytes = max(1, int(page_bytes))
        self.program_s = float(program_s)
        self.erase_s = float(erase_s)
        # End of the last program or erase booked on each plane, and the pages
        # each plane has programmed (a new erase block every pages_per_block).
        self.free = np.zeros(self.planes)
        self.pages = np.zeros(self.planes, dtype=np.int64)
        # A group whose keys always cover all of its planes keeps one state
        # for every plane; it is held as numbers until a key covers part of it.
        self._even = [True] * self.groups
        self._even_free = [0.0] * self.groups
        self._even_pages = [0] * self.groups
        self._cursor = [0] * self.groups
        self.erases = 0

    def page_count(self, nbytes: int) -> int:
        return max(1, -(-int(nbytes) // self.page_bytes))

    def claim(self, group: int, pages: int) -> int:
        """First plane of ``pages`` pages appended to ``group``'s stripe."""
        offset = self._cursor[group]
        self._cursor[group] = (offset + pages) % self.width
        return group * self.width + offset

    def _spans(self, start: int, pages: int):
        """(planes, pages on each) for ``pages`` pages striped from ``start``."""
        group, offset = divmod(start, self.width)
        base = group * self.width
        rounds, rest = divmod(pages, self.width)
        if rest == 0:
            return [(slice(base, base + self.width), rounds)]
        if rounds == 0:
            end = offset + rest
            if end <= self.width:
                return [(slice(base + offset, base + end), 1)]
            return [
                (slice(base + offset, base + self.width), 1),
                (slice(base, base + end - self.width), 1),
            ]
        counts = np.full(self.width, rounds, dtype=np.int64)
        counts[(offset + np.arange(rest)) % self.width] += 1
        return [(slice(base, base + self.width), counts)]

    def ready(self, start: int, pages: int) -> float:
        """When every program and erase booked on these pages' planes ends."""
        group = start // self.width
        if self._even[group]:
            return self._even_free[group]
        return max(float(self.free[s].max()) for s, _ in self._spans(start, pages))

    def ready_all(self) -> float:
        """When every program and erase booked on any plane ends."""
        ends = [self._even_free[g] for g in range(self.groups) if self._even[g]]
        if len(ends) < self.groups:
            ends.append(float(self.free.max()))  # even groups' arrays stay at 0
        return max(ends)

    def program(self, start: int, pages: int, earliest: float, done: float) -> float:
        """Book the pages' programs and return when the last one ends.

        The bytes arrive so that a plane's programs end at ``done`` (the
        tier's lane model); a plane still busy, or erasing the block it
        opens, starts them later. An erase starts no earlier than
        ``earliest``, the time the write reached the device.
        """
        group = start // self.width
        rounds, rest = divmod(pages, self.width)
        if rest == 0 and self._even[group]:
            return self._program_even(group, rounds, earliest, done)
        self._split(group)
        finish = done
        for planes, count in self._spans(start, pages):
            busy = self.free[planes]
            begin = np.maximum(busy, done - count * self.program_s)
            if self.erase_s > 0:
                before = self.pages[planes]
                if isinstance(count, int) and count == 1:
                    opened = (before % self.pages_per_block == 0).astype(np.int64)
                else:
                    ppb = self.pages_per_block
                    opened = (before + count - 1) // ppb - (before - 1) // ppb
                erases = int(opened.sum())
                if erases:
                    erased = np.maximum(busy, earliest) + opened * self.erase_s
                    np.maximum(begin, np.where(opened > 0, erased, begin), out=begin)
                    self.erases += erases
                before += count
            begin += count * self.program_s
            self.free[planes] = begin
            finish = max(finish, float(begin.max()))
        return finish

    def _program_even(self, group, count, earliest, done) -> float:
        """``program`` for a key that covers every plane of an even group."""
        busy = self._even_free[group]
        begin = max(busy, done - count * self.program_s)
        if self.erase_s > 0:
            before = self._even_pages[group]
            ppb = self.pages_per_block
            opened = (before + count - 1) // ppb - (before - 1) // ppb
            if opened:
                begin = max(begin, max(busy, earliest) + opened * self.erase_s)
                self.erases += opened * self.width
            self._even_pages[group] = before + count
        end = begin + count * self.program_s
        self._even_free[group] = end
        return max(done, end)

    def _split(self, group) -> None:
        """Give an even group's planes their own state."""
        if self._even[group]:
            planes = slice(group * self.width, (group + 1) * self.width)
            self.free[planes] = self._even_free[group]
            self.pages[planes] = self._even_pages[group]
            self._even[group] = False

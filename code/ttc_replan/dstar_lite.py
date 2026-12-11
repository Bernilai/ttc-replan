"""Compact deterministic D* Lite planner for two-dimensional occupancy grids.

The implementation follows Koenig and Likhachev's backward-search formulation:
``rhs`` and ``g`` values are maintained from the goal, and only vertices affected
by changed edge costs are repaired during replanning.
"""

from __future__ import annotations

import heapq
import math
import time
from collections.abc import Iterable

import numpy as np

Cell = tuple[int, int]
Key = tuple[float, float]
_INF = float("inf")


class DStarLite:
    """Incremental shortest-path planner on a fixed-size occupancy grid.

    Coordinates are ``(x, y)`` while NumPy masks are indexed as ``mask[y, x]``.
    Diagonal moves are allowed without an additional corner-cutting restriction.
    """

    def __init__(self, width: int, height: int, connectivity: int = 8):
        """Create a planner; ``connectivity`` must be 4 or 8."""
        if width <= 0 or height <= 0:
            raise ValueError("width and height must be positive")
        if connectivity not in (4, 8):
            raise ValueError("connectivity must be 4 or 8")

        self.width = int(width)
        self.height = int(height)
        self.connectivity = connectivity
        self._blocked = np.zeros((height, width), dtype=bool)

        self._g = np.full((height, width), _INF, dtype=float)
        self._rhs = np.full((height, width), _INF, dtype=float)
        self._queue: list[tuple[float, float, int, int]] = []
        self._queued_keys: dict[Cell, Key] = {}
        self._pending_changes: set[Cell] = set()

        self._start: Cell | None = None
        self._goal: Cell | None = None
        self._last_start: Cell | None = None
        self._km = 0.0
        self._expanded = 0
        self._stats: dict[str, float | int] = {
            "planning_time_ms": 0.0,
            "expanded_nodes": 0,
            "path_length": 0,
        }

    def set_obstacle(self, x: int, y: int, blocked: bool) -> None:
        """Set one cell's occupancy and remember the change for the next replan."""
        cell = (x, y)
        self._validate_cell(cell)
        value = bool(blocked)
        if bool(self._blocked[y, x]) != value:
            self._blocked[y, x] = value
            self._pending_changes.add(cell)

    def set_obstacles_from_mask(self, mask: np.ndarray) -> None:
        """Replace occupancy from a ``(H, W)`` mask where True means blocked."""
        array = np.asarray(mask, dtype=bool)
        expected = (self.height, self.width)
        if array.shape != expected:
            raise ValueError(f"mask shape must be {expected}, got {array.shape}")

        changed_y, changed_x = np.nonzero(array != self._blocked)
        self._blocked = array.copy()
        self._pending_changes.update(
            (int(x), int(y)) for y, x in zip(changed_y, changed_x)
        )

    def plan(
        self, start: tuple[int, int], goal: tuple[int, int]
    ) -> list[tuple[int, int]]:
        """Initial plan including start and goal, or ``[]`` when none exists."""
        self._validate_cell(start)
        self._validate_cell(goal)
        started = time.perf_counter()
        self._initialize(start, goal)
        self._compute_shortest_path()
        path = self._extract_path()
        self._record_stats(started, path)
        return path

    def update_and_replan(
        self,
        start: tuple[int, int],
        goal: tuple[int, int],
        changed_cells: list[tuple[int, int, bool]] | None = None,
    ) -> list[tuple[int, int]]:
        """Incrementally repair a path after occupancy changes.

        ``changed_cells`` entries are ``(x, y, blocked)``. Changes previously
        made through either occupancy setter are included automatically.
        Changing the goal starts a fresh D* Lite search, as required by the
        algorithm; moving the start preserves and repairs the existing search.
        """
        self._validate_cell(start)
        self._validate_cell(goal)
        started = time.perf_counter()

        explicit_changes: set[Cell] = set()
        if changed_cells is not None:
            for x, y, blocked in changed_cells:
                cell = (x, y)
                self._validate_cell(cell)
                if bool(self._blocked[y, x]) != bool(blocked):
                    self._blocked[y, x] = bool(blocked)
                    explicit_changes.add(cell)

        all_changes = explicit_changes | self._pending_changes
        self._pending_changes.clear()

        if self._start is None or self._goal != goal:
            self._initialize(start, goal)
        else:
            assert self._last_start is not None
            self._km += self._heuristic(self._last_start, start)
            self._start = start
            self._last_start = start
            self._repair_changed_cells(all_changes)

        self._compute_shortest_path()
        path = self._extract_path()
        self._record_stats(started, path)
        return path

    @property
    def last_planning_stats(self) -> dict:
        """Return timing, expanded-node count, and returned path node count."""
        return dict(self._stats)

    def _initialize(self, start: Cell, goal: Cell) -> None:
        self._g.fill(_INF)
        self._rhs.fill(_INF)
        self._queue.clear()
        self._queued_keys.clear()
        self._pending_changes.clear()
        self._start = start
        self._last_start = start
        self._goal = goal
        self._km = 0.0
        self._expanded = 0
        self._set_rhs(goal, 0.0)
        self._insert(goal)

    def _compute_shortest_path(self) -> None:
        assert self._start is not None
        self._expanded = 0

        while (
            self._top_key() < self._calculate_key(self._start)
            or not self._consistent(self._start)
        ):
            popped = self._pop()
            if popped is None:
                break
            old_key, cell = popped
            new_key = self._calculate_key(cell)
            self._expanded += 1

            if old_key < new_key:
                self._insert(cell)
            elif self._g_value(cell) > self._rhs_value(cell):
                self._set_g(cell, self._rhs_value(cell))
                for predecessor in self._neighbors(cell):
                    self._update_vertex(predecessor)
            else:
                self._set_g(cell, _INF)
                self._update_vertex(cell)
                for predecessor in self._neighbors(cell):
                    self._update_vertex(predecessor)

    def _update_vertex(self, cell: Cell) -> None:
        assert self._goal is not None
        if cell != self._goal:
            best = min(
                (
                    self._cost(cell, successor) + self._g_value(successor)
                    for successor in self._neighbors(cell)
                ),
                default=_INF,
            )
            self._set_rhs(cell, best)

        self._queued_keys.pop(cell, None)
        if not self._consistent(cell):
            self._insert(cell)

    def _repair_changed_cells(self, changed: Iterable[Cell]) -> None:
        affected: set[Cell] = set()
        for cell in changed:
            affected.add(cell)
            affected.update(self._neighbors(cell))
        for cell in sorted(affected, key=lambda item: (item[1], item[0])):
            self._update_vertex(cell)

    def _extract_path(self) -> list[Cell]:
        assert self._start is not None and self._goal is not None
        if self._is_blocked(self._start) or self._is_blocked(self._goal):
            return []
        if self._start == self._goal:
            return [self._start]
        if math.isinf(self._g_value(self._start)):
            return []

        path = [self._start]
        visited = {self._start}
        current = self._start
        max_steps = self.width * self.height

        for _ in range(max_steps):
            candidates = [
                (self._cost(current, nxt) + self._g_value(nxt), nxt[1], nxt[0], nxt)
                for nxt in self._neighbors(current)
                if not math.isinf(self._cost(current, nxt))
            ]
            if not candidates:
                return []
            _, _, _, next_cell = min(candidates)
            if math.isinf(self._g_value(next_cell)) or next_cell in visited:
                return []
            path.append(next_cell)
            if next_cell == self._goal:
                return path
            visited.add(next_cell)
            current = next_cell
        return []

    def _calculate_key(self, cell: Cell) -> Key:
        assert self._start is not None
        value = min(self._g_value(cell), self._rhs_value(cell))
        return value + self._heuristic(self._start, cell) + self._km, value

    def _insert(self, cell: Cell) -> None:
        key = self._calculate_key(cell)
        self._queued_keys[cell] = key
        heapq.heappush(self._queue, (key[0], key[1], cell[0], cell[1]))

    def _top_key(self) -> Key:
        self._discard_stale_entries()
        if not self._queue:
            return _INF, _INF
        return self._queue[0][0], self._queue[0][1]

    def _pop(self) -> tuple[Key, Cell] | None:
        self._discard_stale_entries()
        if not self._queue:
            return None
        key1, key2, x, y = heapq.heappop(self._queue)
        cell = (x, y)
        self._queued_keys.pop(cell, None)
        return (key1, key2), cell

    def _discard_stale_entries(self) -> None:
        while self._queue:
            key1, key2, x, y = self._queue[0]
            if self._queued_keys.get((x, y)) == (key1, key2):
                return
            heapq.heappop(self._queue)

    def _neighbors(self, cell: Cell) -> list[Cell]:
        x, y = cell
        offsets = (
            ((-1, 0), (0, -1), (1, 0), (0, 1))
            if self.connectivity == 4
            else (
                (-1, 0),
                (0, -1),
                (1, 0),
                (0, 1),
                (-1, -1),
                (1, -1),
                (-1, 1),
                (1, 1),
            )
        )
        return [
            (x + dx, y + dy)
            for dx, dy in offsets
            if 0 <= x + dx < self.width and 0 <= y + dy < self.height
        ]

    def _cost(self, first: Cell, second: Cell) -> float:
        if self._is_blocked(first) or self._is_blocked(second):
            return _INF
        dx = abs(first[0] - second[0])
        dy = abs(first[1] - second[1])
        return math.sqrt(2.0) if dx == 1 and dy == 1 else 1.0

    def _heuristic(self, first: Cell, second: Cell) -> float:
        dx = abs(first[0] - second[0])
        dy = abs(first[1] - second[1])
        if self.connectivity == 4:
            return float(dx + dy)
        diagonal = min(dx, dy)
        return float(max(dx, dy) + (math.sqrt(2.0) - 1.0) * diagonal)

    def _consistent(self, cell: Cell) -> bool:
        return self._g_value(cell) == self._rhs_value(cell)

    def _is_blocked(self, cell: Cell) -> bool:
        return bool(self._blocked[cell[1], cell[0]])

    def _g_value(self, cell: Cell) -> float:
        return float(self._g[cell[1], cell[0]])

    def _rhs_value(self, cell: Cell) -> float:
        return float(self._rhs[cell[1], cell[0]])

    def _set_g(self, cell: Cell, value: float) -> None:
        self._g[cell[1], cell[0]] = value

    def _set_rhs(self, cell: Cell, value: float) -> None:
        self._rhs[cell[1], cell[0]] = value

    def _validate_cell(self, cell: Cell) -> None:
        if (
            len(cell) != 2
            or not isinstance(cell[0], (int, np.integer))
            or not isinstance(cell[1], (int, np.integer))
        ):
            raise ValueError("cell must be a pair of integer coordinates")
        x, y = cell
        if not (0 <= x < self.width and 0 <= y < self.height):
            raise ValueError(f"cell {cell} is outside the grid")

    def _record_stats(self, started: float, path: list[Cell]) -> None:
        self._stats = {
            "planning_time_ms": float((time.perf_counter() - started) * 1000.0),
            "expanded_nodes": int(self._expanded),
            "path_length": len(path),
        }

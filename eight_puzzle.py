#!/usr/bin/env python3
"""8-puzzle solver using breadth-first search.

    python eight_puzzle.py              # window version (falls back to text)
    python eight_puzzle.py --console    # text version with the measurements
    python eight_puzzle.py --json out.json   # also save the numbers as JSON

Only the Python standard library is used (collections, tkinter).
"""

import json
import random
import sys
import time
from collections import deque

GOAL = (1, 2, 3, 4, 5, 6, 7, 8, 0)
BLANK = 0

# For every blank position, the positions it can move to and the direction
# the blank travels. Positions are numbered row by row from 0 to 8.
NEIGHBOURS = (
    ((1, "Right"), (3, "Down")),
    ((0, "Left"), (2, "Right"), (4, "Down")),
    ((1, "Left"), (5, "Down")),
    ((0, "Up"), (4, "Right"), (6, "Down")),
    ((1, "Up"), (3, "Left"), (5, "Right"), (7, "Down")),
    ((2, "Up"), (4, "Left"), (8, "Down")),
    ((3, "Up"), (7, "Right")),
    ((4, "Up"), (6, "Left"), (8, "Right")),
    ((5, "Up"), (7, "Left")),
)

OPPOSITE = {"Up": "Down", "Down": "Up", "Left": "Right", "Right": "Left"}


# ----------------------------------------------------------------------
# Puzzle rules
# ----------------------------------------------------------------------
def inversions(state):
    """Number of pairs of tiles that are in the reverse of the goal order."""
    tiles = [tile for tile in state if tile != BLANK]
    count = 0
    for i in range(len(tiles)):
        for j in range(i + 1, len(tiles)):
            if tiles[i] > tiles[j]:
                count += 1
    return count


def is_solvable(state):
    """A 3x3 puzzle is solvable when the number of inversions is even."""
    return inversions(state) % 2 == 0


def neighbours(state):
    """Yield (new state, direction the blank moves, tile that slides)."""
    blank = state.index(BLANK)
    for new_blank, direction in NEIGHBOURS[blank]:
        tile = state[new_blank]
        moved = list(state)
        moved[blank] = tile
        moved[new_blank] = BLANK
        yield tuple(moved), direction, tile


def shuffled_state(moves, seed=None):
    """A solvable state reached by `moves` random moves from the goal."""
    rng = random.Random(seed)
    state = GOAL
    previous_blank = None
    for _ in range(moves):
        blank = state.index(BLANK)
        options = [(pos, name) for pos, name in NEIGHBOURS[blank]
                   if pos != previous_blank]
        new_blank, _ = rng.choice(options)
        tiles = list(state)
        tiles[blank], tiles[new_blank] = tiles[new_blank], tiles[blank]
        previous_blank = blank
        state = tuple(tiles)
    return state


# ----------------------------------------------------------------------
# Breadth-first search
# ----------------------------------------------------------------------
def solve(start, goal=GOAL):
    """Find the shortest move sequence from start to goal with BFS.

    The frontier is a FIFO queue, so states come out in order of their
    distance from the start and the first path that reaches the goal is a
    shortest one. `parents` remembers, for every state already reached, the
    state it came from and the move that produced it; the solution path is
    rebuilt by walking those pointers back from the goal.
    """
    result = {
        "start": start,
        "solved": False,
        "reason": "",
        "path": [],
        "depth": None,
        "nodes_expanded": 0,
        "max_frontier": 0,
        "time": 0.0,
    }

    if not is_solvable(start):
        result["reason"] = "unsolvable"
        return result

    started = time.perf_counter()

    parents = {start: None}
    frontier = deque([start])
    nodes_expanded = 0
    max_frontier = 1
    found = start == goal

    while frontier and not found:
        state = frontier.popleft()
        nodes_expanded += 1
        for new_state, direction, tile in neighbours(state):
            if new_state in parents:
                continue
            parents[new_state] = (state, direction, tile)
            if new_state == goal:
                found = True
                break
            frontier.append(new_state)
        if len(frontier) > max_frontier:
            max_frontier = len(frontier)

    elapsed = time.perf_counter() - started

    if not found:
        result["reason"] = "unreachable"
        result["nodes_expanded"] = nodes_expanded
        result["max_frontier"] = max_frontier
        result["time"] = elapsed
        return result

    path = []
    state = goal
    while True:
        entry = parents[state]
        if entry is None:
            path.append((state, None, None))
            break
        parent_state, direction, tile = entry
        path.append((state, direction, tile))
        state = parent_state
    path.reverse()

    result["solved"] = True
    result["path"] = path
    result["depth"] = len(path) - 1
    result["nodes_expanded"] = nodes_expanded
    result["max_frontier"] = max_frontier
    result["time"] = elapsed
    return result


def move_text(direction, tile):
    return "blank moves {0}, tile {1} slides {2}".format(
        direction, tile, OPPOSITE[direction])


# ----------------------------------------------------------------------
# Text version
# ----------------------------------------------------------------------
def format_state(state):
    lines = ["+---+---+---+"]
    for row in range(3):
        cells = "".join("| {} ".format(" " if v == BLANK else v)
                        for v in state[row * 3:row * 3 + 3])
        lines.append(cells + "|")
    lines.append("+---+---+---+")
    return "\n".join(lines)


DEMO_PUZZLES = [
    ("Puzzle 1 (easy)", (1, 2, 3, 5, 7, 6, 4, 8, 0)),
    ("Puzzle 2 (medium)", (1, 3, 0, 8, 7, 5, 4, 6, 2)),
    ("Puzzle 3 (hard)", (6, 8, 7, 3, 0, 1, 5, 2, 4)),
    ("Puzzle 4 (hardest)", (8, 6, 7, 2, 5, 4, 3, 0, 1)),
    ("Puzzle 5 (unsolvable)", (1, 2, 3, 4, 5, 6, 8, 7, 0)),
]


def print_result(name, result):
    print("=" * 62)
    print(name)
    print("=" * 62)
    print("Start state:")
    print(format_state(result["start"]))

    if not result["solved"]:
        if result["reason"] == "unsolvable":
            print("This state cannot reach the goal: it has an odd number "
                  "of inversions ({0}), so no sequence of moves will solve "
                  "it.\n".format(inversions(result["start"])))
        else:
            print("No solution found.\n")
        return

    print("Solution in {0} moves:".format(result["depth"]))
    print()
    for step, (state, direction, tile) in enumerate(result["path"]):
        if step > 0:
            print("Step {0}: {1}".format(step, move_text(direction, tile)))
        print(format_state(state))
    print("Nodes expanded : {0}".format(result["nodes_expanded"]))
    print("Largest frontier: {0} states".format(result["max_frontier"]))
    print("Path length    : {0} moves".format(result["depth"]))
    print("Time           : {0:.4f} s".format(result["time"]))
    print()


def print_summary(rows):
    print("=" * 70)
    print("Summary")
    print("=" * 70)
    print("{:<22}{:>7}{:>16}{:>15}{:>11}".format(
        "Puzzle", "Moves", "Nodes expanded", "Max frontier", "Time (s)"))
    print("-" * 70)
    for row in rows:
        if row["solved"]:
            print("{:<22}{:>7}{:>16}{:>15}{:>11.4f}".format(
                row["name"], row["depth"], row["nodes_expanded"],
                row["max_frontier"], row["time"]))
        else:
            print("{:<22}{:>7}{:>16}{:>15}{:>11}".format(
                row["name"], "-", "-", "-", "-"))
    print("-" * 70)
    print()


def run_console(json_path=None):
    print()
    print("8-PUZZLE SOLVER - BREADTH-FIRST SEARCH")
    print("Goal state:")
    print(format_state(GOAL))

    rows = []
    for name, start in DEMO_PUZZLES:
        result = solve(start)
        print_result(name, result)
        rows.append({
            "name": name,
            "start": list(start),
            "solved": result["solved"],
            "reason": result["reason"],
            "depth": result["depth"],
            "nodes_expanded": result["nodes_expanded"],
            "max_frontier": result["max_frontier"],
            "time": result["time"],
        })

    print_summary(rows)

    if json_path:
        with open(json_path, "w", encoding="utf-8") as handle:
            json.dump(rows, handle, indent=2)
        print("Results written to {0}".format(json_path))


# ----------------------------------------------------------------------
# Window version
# ----------------------------------------------------------------------
BG = "#151726"
PANEL = "#1f2237"
TILE = "#6c8cff"
TILE_TEXT = "#0b0d17"
TILE_DONE = "#38c98a"
MUTED = "#8b8ba7"
WHITE = "#ececf5"

TILE_SIZE = 104
GAP = 8
BOARD_SIZE = 3 * TILE_SIZE + 4 * GAP


class PuzzleWindow:
    """The 8-puzzle drawn as tiles, with buttons for shuffle, solve and step."""

    def __init__(self, root, delay=320):
        import tkinter as tk

        self.tk = tk
        self.root = root
        self.delay = delay
        self.path = []
        self.step = 0
        self.after_id = None
        self.search_result = None
        self.start_state = shuffled_state(14, seed=21)
        self.state = self.start_state

        root.title("8-Puzzle Solver - BFS")
        root.configure(bg=BG)
        root.geometry("480x706")
        root.resizable(False, False)

        tk.Label(root, text="8-PUZZLE SOLVER", bg=BG, fg=WHITE,
                 font=("Segoe UI", 19, "bold")).pack(pady=(20, 0))
        tk.Label(root, text="breadth-first search", bg=BG, fg=MUTED,
                 font=("Segoe UI", 11)).pack(pady=(2, 14))

        self.canvas = tk.Canvas(root, width=BOARD_SIZE, height=BOARD_SIZE,
                                bg=BG, highlightthickness=0)
        self.canvas.pack()
        self.canvas.bind("<Button-1>", self.tile_clicked)

        self.stats = tk.Label(root, text="", bg=BG, fg=WHITE,
                              font=("Consolas", 10))
        self.stats.pack(pady=(14, 2))
        self.status = tk.Label(root, text="", bg=BG, fg=MUTED,
                               font=("Segoe UI", 10))
        self.status.pack(pady=(0, 10))

        top_row = tk.Frame(root, bg=BG)
        top_row.pack()
        self.new_button = self._button(top_row, "New puzzle", self.new_puzzle)
        self.solve_button = self._button(top_row, "Solve", self.solve_clicked)
        self.new_button.pack(side="left", padx=5)
        self.solve_button.pack(side="left", padx=5)

        bottom_row = tk.Frame(root, bg=BG)
        bottom_row.pack(pady=(8, 0))
        self.step_button = self._button(bottom_row, "Next step",
                                        self.step_clicked)
        self.reset_button = self._button(bottom_row, "Reset",
                                         self.reset_clicked)
        self.step_button.pack(side="left", padx=5)
        self.reset_button.pack(side="left", padx=5)

        self.speed = tk.Scale(root, from_=60, to=700, resolution=20,
                              orient="horizontal", label="delay per move (ms)",
                              bg=BG, fg=MUTED, troughcolor=PANEL, bd=0,
                              highlightthickness=0, length=260,
                              font=("Segoe UI", 9), command=self.set_delay)
        self.speed.set(delay)
        self.speed.pack(pady=(12, 0))

        self.draw()
        self.show_stats()
        self.set_status("Press Solve to search for the shortest solution.")

    # -- small helpers -------------------------------------------------
    def _button(self, parent, text, command):
        tk = self.tk
        return tk.Button(parent, text=text, command=command, bg=PANEL,
                         fg=WHITE, activebackground=TILE, activeforeground=BG,
                         relief="flat", bd=0, highlightthickness=0,
                         padx=16, pady=8, font=("Segoe UI", 10),
                         cursor="hand2")

    def set_delay(self, value):
        self.delay = int(float(value))

    def set_status(self, text):
        self.status.config(text=text)

    def show_stats(self):
        if not self.search_result:
            self.stats.config(text="moves: -    nodes expanded: -    "
                                   "frontier: -    time: -")
            return
        result = self.search_result
        self.stats.config(text="moves: {0}    nodes expanded: {1}    "
                               "frontier: {2}    time: {3:.3f} s".format(
                                   result["depth"], result["nodes_expanded"],
                                   result["max_frontier"], result["time"]))

    # -- drawing -------------------------------------------------------
    def _tile(self, x, y, size, fill):
        radius = 14
        points = [x + radius, y, x + size - radius, y, x + size, y,
                  x + size, y + radius, x + size, y + size - radius,
                  x + size, y + size, x + size - radius, y + size,
                  x + radius, y + size, x, y + size, x, y + size - radius,
                  x, y + radius, x, y]
        return self.canvas.create_polygon(points, smooth=True, fill=fill,
                                          outline="")

    def draw(self, solved=False):
        self.canvas.delete("all")
        for index, value in enumerate(self.state):
            row, col = divmod(index, 3)
            x = GAP + col * (TILE_SIZE + GAP)
            y = GAP + row * (TILE_SIZE + GAP)
            if value == BLANK:
                self.canvas.create_rectangle(x, y, x + TILE_SIZE,
                                             y + TILE_SIZE, fill=PANEL,
                                             outline="")
                continue
            correct = solved or self.state == GOAL
            self._tile(x, y, TILE_SIZE, TILE_DONE if correct else TILE)
            self.canvas.create_text(x + TILE_SIZE / 2, y + TILE_SIZE / 2,
                                    text=str(value), fill=TILE_TEXT,
                                    font=("Segoe UI", 30, "bold"))

    # -- mouse ---------------------------------------------------------
    def index_at(self, x, y):
        """Which board square a click landed on, or None if outside one."""
        step = TILE_SIZE + GAP
        col = (x - GAP) // step
        row = (y - GAP) // step
        if not (0 <= col < 3 and 0 <= row < 3):
            return None
        # reject clicks that fall in the gap between two tiles
        if (x - GAP) - col * step > TILE_SIZE:
            return None
        if (y - GAP) - row * step > TILE_SIZE:
            return None
        return row * 3 + col

    def tile_clicked(self, event):
        index = self.index_at(event.x, event.y)
        if index is None:
            return
        if self.state[index] == BLANK:
            return
        blank = self.state.index(BLANK)
        if index not in [square for square, _ in NEIGHBOURS[blank]]:
            return
        self.cancel_animation()
        self.path = []
        self.search_result = None
        self.step = 0
        moved = list(self.state)
        moved[blank] = moved[index]
        moved[index] = BLANK
        self.state = tuple(moved)
        self.start_state = self.state
        self.draw()
        self.show_stats()
        if self.state == GOAL:
            self.set_status("solved by hand")
        else:
            self.set_status("manual move. Press Solve for the shortest "
                            "solution from here.")

    # -- actions -------------------------------------------------------
    def cancel_animation(self):
        if self.after_id is not None:
            self.root.after_cancel(self.after_id)
            self.after_id = None

    def go_to_step(self, step):
        self.step = step
        state, direction, tile = self.path[step]
        self.state = state
        last = len(self.path) - 1
        self.draw(solved=step == last)
        if tile is None:
            self.set_status("start state")
        else:
            self.set_status("step {0} of {1}   {2}".format(
                step, last, move_text(direction, tile)))

    def new_puzzle(self):
        self.cancel_animation()
        self.path = []
        self.search_result = None
        self.start_state = shuffled_state(18, seed=random.randrange(10000))
        self.state = self.start_state
        self.step = 0
        self.draw()
        self.show_stats()
        self.set_status("Press Solve to search for the shortest solution.")

    def reset_clicked(self):
        self.cancel_animation()
        if self.path:
            self.go_to_step(0)
        else:
            self.state = self.start_state
            self.draw()
            self.set_status("start state")

    def solve_clicked(self):
        import threading

        self.cancel_animation()
        self.search_result = None
        self.path = []
        start = self.state
        self.set_status("searching ...")
        self.show_stats()
        self.solve_button.config(state="disabled")

        def work():
            self.search_result = solve(start)

        # The search runs in a worker thread so the window keeps responding;
        # poll_result picks the answer up on the main thread.
        threading.Thread(target=work, daemon=True).start()
        self.root.after(40, self.poll_result)

    def poll_result(self):
        if self.search_result is None:
            self.after_id = self.root.after(40, self.poll_result)
            return
        self.after_id = None
        self.solve_button.config(state="normal")
        self.show_stats()
        if not self.search_result["solved"]:
            self.set_status("this state is unsolvable: no sequence of moves "
                            "reaches the goal")
            return
        self.path = self.search_result["path"]
        self.go_to_step(0)
        self.after_id = self.root.after(self.delay, self.animate)

    def animate(self):
        if self.step >= len(self.path) - 1:
            self.after_id = None
            return
        self.go_to_step(self.step + 1)
        self.after_id = self.root.after(self.delay, self.animate)

    def step_clicked(self):
        self.cancel_animation()
        if not self.path:
            result = solve(self.state)
            self.search_result = result
            self.show_stats()
            if not result["solved"]:
                self.set_status("this state is unsolvable: no sequence of "
                                "moves reaches the goal")
                return
            self.path = result["path"]
            self.go_to_step(0)
            return
        if self.step < len(self.path) - 1:
            self.go_to_step(self.step + 1)


def run_window():
    import tkinter as tk

    root = tk.Tk()
    PuzzleWindow(root)
    root.mainloop()


# ----------------------------------------------------------------------
def main(argv):
    json_path = None
    if "--json" in argv:
        position = argv.index("--json")
        if position + 1 < len(argv):
            json_path = argv[position + 1]

    if "--console" not in argv:
        try:
            run_window()
            return 0
        except Exception as error:
            print("Could not open the window: {0}".format(error))
            print("Showing the text version instead.\n")

    run_console(json_path)
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))

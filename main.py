"""Fastest batch maze solver.

Each maze becomes one big integer used as a bitboard: one bit per cell
(row stride includes the newline, which is a wall bit, so left/right
shifts can never wrap into the neighbouring row).  A breadth-first
search level is then a handful of C-speed shifts/ands on that integer,
independent of how many cells the frontier holds.

The one shape a bitboard handles badly is a very long one-cell-wide
corridor: thousands of levels, each costing O(grid words), while the
frontier is a single cell.  If the search is still running after many
levels and the frontier has stayed tiny, we abandon the bitboard and
restart that maze with a flat bytearray BFS, whose cost is O(cells).
"""

import os
import sys

# Translation table mapping a maze byte to the ASCII digit '1' for an
# open cell ('.', 'S', 'E') and '0' for everything else ('#', '\n'),
# so int(translated, 2) is the open-cell bitmask.
_table = bytearray(b"0" * 256)
for _byte in b".SE":
    _table[_byte] = 49  # ord('1')
TABLE = bytes(_table)
del _table, _byte


def cell_bfs(raw, stride, start, target):
    """Plain BFS over a wall-padded flat bytearray; returns steps or -1."""
    grid = bytearray(b"#" * stride)
    grid += raw.replace(b"\n", b"#")  # row ends become wall cells
    grid += b"#" * stride
    start += stride
    target += stride
    grid[start] = 35  # '#': visited cells are marked as walls
    queue = [start]
    append = queue.append
    head = 0
    depth = 0
    while head < len(queue):
        end = len(queue)
        while head < end:
            cell = queue[head]
            head += 1
            if cell == target:
                return depth
            nxt = cell + 1
            if grid[nxt] != 35:
                grid[nxt] = 35
                append(nxt)
            nxt = cell - 1
            if grid[nxt] != 35:
                grid[nxt] = 35
                append(nxt)
            nxt = cell + stride
            if grid[nxt] != 35:
                grid[nxt] = 35
                append(nxt)
            nxt = cell - stride
            if grid[nxt] != 35:
                grid[nxt] = 35
                append(nxt)
        depth += 1
    return -1


def solve_maze(raw, rows, cols):
    stride = cols + 1  # each raw row ends with '\n', a wall cell
    size = rows * stride
    start = raw.find(83)  # 'S'
    target = raw.find(69)  # 'E'
    # int(..., 2) puts raw[0] at the most significant bit, so cell i
    # is bit (size - 1 - i); neighbour offsets are still +-1, +-stride.
    unvisited = int(raw.translate(TABLE), 2)
    open_cells = unvisited.bit_count()
    frontier = 1 << (size - 1 - start)
    target_bit = 1 << (size - 1 - target)
    unvisited ^= frontier
    depth = 0
    while True:
        frontier = (
            (frontier << 1)
            | (frontier >> 1)
            | (frontier << stride)
            | (frontier >> stride)
        ) & unvisited
        if not frontier:
            return -1
        depth += 1
        if frontier & target_bit:
            return depth
        unvisited ^= frontier
        # Long corridor: many levels spent, frontier still a few cells,
        # and few cells visited overall (so this is not a wide search
        # whose frontier merely shrank near the target).  A per-cell BFS
        # finishes such mazes far sooner than continuing to shift a
        # grid-sized integer once per step.
        if (
            depth >= 64
            and not depth & 63
            and frontier.bit_count() <= 3
            and open_cells - unvisited.bit_count() <= depth * 4
        ):
            return cell_bfs(raw, stride, start, target)


def solve(data):
    newline = data.find(b"\n")
    count = int(data[:newline])
    pos = newline + 1
    answers = []
    append = answers.append
    for _ in range(count):
        space = data.find(b" ", pos)
        newline = data.find(b"\n", space)
        rows = int(data[pos:space])
        cols = int(data[space + 1 : newline])
        begin = newline + 1
        end = begin + rows * (cols + 1)
        append(str(solve_maze(data[begin:end], rows, cols)))
        pos = end
    return ("\n".join(answers) + "\n").encode()


def main():
    in_dir = os.environ.get("MAKEFUN_INPUT_DIR")
    out_dir = os.environ.get("MAKEFUN_OUTPUT_DIR") or "/output"
    if not in_dir:
        # No mounted input directory named: the listing's sample check
        # pipes the batch through standard input.  In grading stdin is
        # closed, so this read returns empty at once and we fall
        # through to the mounted /input directory.
        try:
            data = sys.stdin.buffer.read()
        except OSError:
            data = b""
        if data:
            sys.stdout.buffer.write(solve(data))
            return
        in_dir = "/input"
    name = None
    for candidate in os.listdir(in_dir):
        if candidate.endswith(".in"):
            name = candidate
            break
    with open(os.path.join(in_dir, name), "rb") as handle:
        data = handle.read()
    result = solve(data)
    with open(os.path.join(out_dir, name[:-3] + ".out"), "wb") as handle:
        handle.write(result)


if __name__ == "__main__":
    main()

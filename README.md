# Nonogram solver — make.fun nonogram-solver-01-run-20261202

One program answers 10 nonogram puzzles (15x15 to 70x70) in a single run:

```
node main.ts
```

It reads `/input/<id>/puzzle.txt` and writes `/output/<id>/solution.txt`
(`#` filled, `.` empty, one line per row). No network, no environment, no
randomness: every budget is counted in line solves, never the wall clock, so
two runs write the same bytes.

## Method

LalaFrogKK-style: fast DP line solver + propagation + fully probing +
backtracking.

1. **Exact DP line solver.** For each row/column, forward/backward
   feasibility tables over its block clues tell which cells every placement
   agrees on; those cells are forced.
2. **Propagation to a fixed point**, with dirty-line tracking.
3. **Fully probing.** Each unknown cell is tried both ways; a value that
   contradicts is ruled out, and cells both trials agree on are set.
4. **Depth-first search** over the remaining unknowns, branching on the
   first unknown cell of the line with the fewest unknowns, probing again
   at nodes with few unknowns left. Iterative, with an explicit stack.
5. **Deterministic work budgets** per puzzle size (counted in line solves).
   A puzzle that runs out of budget is still answered with its partial grid
   (unknowns written empty), so the entry always passes the format gate.

## Practice-set result (kit's `grade-local`, process driver)

Score **600,000** (6 of 10 puzzles solved: i001–i006), in ~14 s wall on this
machine — well inside the 60 s wall for the whole set. The house baseline
(line-guess 1.0.0) scores 200,000 on the same set (i001, i003).

The four 60–70 puzzles are left partial by v1: after line solving, ~4,000
of ~4,500 cells stay unknown, and full probing sets about one cell per pass
on them, so they need a different search (line-placements / local search)
— planned for v2.

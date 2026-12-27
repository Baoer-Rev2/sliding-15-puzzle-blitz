"""Sliding 15-Puzzle Blitz: Exact Dual Felner-Korf-Hanan 5-5-5 PDB Bucketed A* Solver.

- Official make.fun File I/O:
    Reads `<MAKEFUN_INPUT_DIR or /input>/<id>.in` (1..14 concatenated 4x4 boards)
    and writes `<MAKEFUN_OUTPUT_DIR or /output>/<id>.out` (one integer per line, UTF-8).
    Falls back to stdin/stdout when no `.in` file is mounted (for local pipe testing).
- Strictly admissible precomputed 5-5-5 Additive Pattern Database (`pdb555.txt`,
  zlib + base64 UTF-8 text, ~694 KiB << 1 MiB, unpacked once per process in ~7 ms):
    * Group A: (1, 2, 3, 4, 7)     -> table tA
    * Group B: (5, 6, 9, 10, 13)   -> table tB
    * Group C: (8, 11, 12, 14, 15) -> table tC (diagonally self-symmetric!)
  Plus exact diagonal reflection (r <-> c):
    * Dual A:  (1, 5, 9, 13, 10)   -> table tA on transposed coordinates
    * Dual B:  (2, 6, 3, 7, 4)     -> table tB on transposed coordinates
    * Dual C:  identical to Group C (reused directly!)
  Heuristic `h = max(hA + hB, dhA + dhB) + hC` is 100% mathematically admissible and parity-exact.
- Exact Bucketed A* with reopening (`best_g`) handles non-consistent admissible heuristics
  and guarantees proven optimal move counts for every solvable 15-puzzle (0..80 moves).
- Pure Python 3.13 standard library only (`base64`, `os`, `sys`, `zlib`), deterministic output.
"""
import os
import sys

NEIGHBORS = (
    (1, 4), (0, 2, 5), (1, 3, 6), (2, 7),
    (0, 5, 8), (1, 4, 6, 9), (2, 5, 7, 10), (3, 6, 11),
    (4, 9, 12), (5, 8, 10, 13), (6, 9, 11, 14), (7, 10, 15),
    (8, 13), (9, 12, 14), (10, 13, 15), (11, 14),
)

TRANSPOSE_POS = tuple(((p & 3) << 2) | (p >> 2) for p in range(16))

# Precomputed moves per blank position z: (nz, nz*4, z*4, z^nz, T(z)^T(nz))
MOVES = tuple(
    tuple((nz, nz << 2, z << 2, z ^ nz, TRANSPOSE_POS[z] ^ TRANSPOSE_POS[nz]) for nz in NEIGHBORS[z])
    for z in range(16)
)

GOAL_ROW = (0, 0, 0, 0, 0, 1, 1, 1, 1, 2, 2, 2, 2, 3, 3, 3)
GOAL_COL = (0, 0, 1, 2, 3, 0, 1, 2, 3, 0, 1, 2, 3, 0, 1, 2)
MD_TABLE = tuple(
    tuple(0 if t == 0 else abs((p >> 2) - GOAL_ROW[t]) + abs((p & 3) - GOAL_COL[t]) for p in range(16))
    for t in range(16)
)

# Original Felner-Korf-Hanan 5-5-5 partition:
# Group 0 (A): (1, 2, 3, 4, 7)     -> shifts (16, 12, 8, 4, 0)
# Group 1 (B): (5, 6, 9, 10, 13)   -> shifts (16, 12, 8, 4, 0)
# Group 2 (C): (8, 11, 12, 14, 15) -> shifts (16, 12, 8, 4, 0)
ORIG_GROUP = (-1, 0, 0, 0, 0, 1, 1, 0, 2, 1, 1, 2, 2, 1, 2, 2)
ORIG_SHIFT = (0, 16, 12, 8, 4, 16, 12, 0, 16, 8, 4, 12, 8, 0, 4, 0)

# Dual (diagonal-reflected) partition (C maps to itself, so group 2 needs no dual update):
# Dual 0 (dA): (1, 5, 9, 13, 10)   -> shifts (16, 12, 8, 4, 0)
# Dual 1 (dB): (2, 6, 3, 7, 4)     -> shifts (16, 12, 8, 4, 0)
DUAL_GROUP = (-1, 0, 1, 1, 1, 0, 1, 1, 2, 0, 0, 2, 2, 0, 2, 2)
DUAL_SHIFT = (0, 16, 16, 8, 0, 12, 12, 4, 0, 8, 0, 0, 0, 4, 0, 0)

_PDB_CACHE = None


def _load_pdb():
    """Lazily load and unpack the 3-table FKH 5-5-5 PDB once per process (~7 ms)."""
    global _PDB_CACHE
    if _PDB_CACHE is not None:
        return _PDB_CACHE
    import base64
    import zlib
    path = os.path.join(os.path.dirname(os.path.abspath(__file__)), "pdb555.txt")
    with open(path, "rb") as f:
        raw = zlib.decompress(base64.b64decode(f.read()))
    mv = memoryview(raw)
    _PDB_CACHE = (mv[0:1048576], mv[1048576:2097152], mv[2097152:3145728])
    return _PDB_CACHE


def _fast_md_solve(board, z, md, max_nodes=400):
    """Exact pure-MD IDA* with tight budget for trivial boards (avoids PDB unpack on 1-board easy files)."""
    neighbors = NEIGHBORS
    md_table = MD_TABLE
    bound = md
    budget = [max_nodes]

    def dfs(z_pos, prev_z, cur_md, rem):
        b_rem = budget[0] - 1
        if b_rem <= 0:
            return -1
        budget[0] = b_rem
        rem1 = rem - 1
        for nz in neighbors[z_pos]:
            if nz == prev_z:
                continue
            tile = board[nz]
            n_md = cur_md - md_table[tile][nz] + md_table[tile][z_pos]
            if n_md <= rem1:
                if not rem1:
                    return 1
                board[z_pos] = tile
                board[nz] = 0
                r = dfs(nz, z_pos, n_md, rem1)
                board[nz] = tile
                board[z_pos] = 0
                if r != 0:
                    return r
        return 0

    while True:
        res = dfs(z, -1, md, bound)
        if res == 1:
            return bound
        if res == -1:
            return -1
        bound += 2


def solve_board(board, pdb=None) -> int:
    """Return exact minimum number of single-tile moves to solve a 16-int board list."""
    z0 = board.index(0)
    md = 0
    md_table = MD_TABLE
    for i, t in enumerate(board):
        if t:
            md += md_table[t][i]
    if md == 0:
        return 0

    # Fast pure-MD path if PDB not yet loaded and board is very close to goal
    if pdb is None and _PDB_CACHE is None and md <= 14:
        ans = _fast_md_solve(board, z0, md)
        if ans >= 0:
            return ans

    tA, tB, tC = pdb if pdb is not None else _load_pdb()
    og = ORIG_GROUP
    os_ = ORIG_SHIFT
    dg = DUAL_GROUP
    ds = DUAL_SHIFT
    tpos = TRANSPOSE_POS
    moves = MOVES

    st0 = 0
    iA = iB = iC = dA = dB = 0
    for p, tile in enumerate(board):
        if tile == 0:
            continue
        st0 |= tile << (p << 2)
        g = og[tile]
        if g == 0:
            iA |= p << os_[tile]
        elif g == 1:
            iB |= p << os_[tile]
        else:
            iC |= p << os_[tile]
        k = dg[tile]
        if k == 0:
            dA |= tpos[p] << ds[tile]
        elif k == 1:
            dB |= tpos[p] << ds[tile]

    hA0 = tA[iA]
    hB0 = tB[iB]
    hC0 = tC[iC]
    dhA0 = tA[dA]
    dhB0 = tB[dB]
    ho0 = hA0 + hB0
    hd0 = dhA0 + dhB0
    h0 = (ho0 if ho0 >= hd0 else hd0) + hC0
    if h0 == 0:
        return 0

    best_g = {st0: 0}
    best_get = best_g.get

    # Flat bucketed A* indexed by f (0..82) and g (0..81), popping highest g first within each f-bucket
    buckets = [None] * 86
    fb = [[] for _ in range(82)]
    fb[0].append((st0, z0, iA, iB, iC, dA, dB, hA0, hB0, hC0, dhA0, dhB0))
    buckets[h0] = fb
    f = h0

    while True:
        fb = buckets[f]
        if fb is None:
            f += 2
            continue
        buckets[f] = None
        top_g = f if f <= 81 else 81
        while True:
            while top_g >= 0 and not fb[top_g]:
                top_g -= 1
            if top_g < 0:
                break
            cg = top_g
            st, z, cA, cB, cC, cdA, cdB, hA, hB, hC, dhA, dhB = fb[cg].pop()
            if best_g[st] < cg:
                continue
            if hA == 0 and hB == 0 and hC == 0:
                return cg
            ng = cg + 1

            for nz, nz4, z4, dx, dtx in moves[z]:
                tile = (st >> nz4) & 15
                nst = st ^ (tile << nz4) ^ (tile << z4)
                pg = best_get(nst)
                if pg is not None and pg <= ng:
                    continue

                g = og[tile]
                if g == 0:
                    nA = cA ^ (dx << os_[tile])
                    nhA = tA[nA]
                    nB, nC, nhB, nhC = cB, cC, hB, hC
                elif g == 1:
                    nB = cB ^ (dx << os_[tile])
                    nhB = tB[nB]
                    nA, nC, nhA, nhC = cA, cC, hA, hC
                else:
                    nC = cC ^ (dx << os_[tile])
                    nhC = tC[nC]
                    nA, nB, nhA, nhB = cA, cB, hA, hB

                ho_ab = nhA + nhB
                if ho_ab == 0 and nhC == 0:
                    if ng <= f:
                        return ng
                    best_g[nst] = ng
                    bnf = buckets[ng]
                    if bnf is None:
                        bnf = [[] for _ in range(82)]
                        buckets[ng] = bnf
                    bnf[ng].append((nst, nz, nA, nB, nC, cdA, cdB, 0, 0, 0, 0, 0))
                    continue

                k = dg[tile]
                if k == 0:
                    ndA = cdA ^ (dtx << ds[tile])
                    ndhA = tA[ndA]
                    ndB, ndhB = cdB, dhB
                elif k == 1:
                    ndB = cdB ^ (dtx << ds[tile])
                    ndhB = tB[ndB]
                    ndA, ndhA = cdA, dhA
                else:
                    ndA, ndB, ndhA, ndhB = cdA, cdB, dhA, dhB

                hd_ab = ndhA + ndhB
                nh = (ho_ab if ho_ab >= hd_ab else hd_ab) + nhC
                nf = ng + nh
                best_g[nst] = ng
                nnode = (nst, nz, nA, nB, nC, ndA, ndB, nhA, nhB, nhC, ndhA, ndhB)
                if nf <= f:
                    fb[ng].append(nnode)
                    if ng > top_g:
                        top_g = ng
                else:
                    bnf = buckets[nf]
                    if bnf is None:
                        bnf = [[] for _ in range(82)]
                        buckets[nf] = bnf
                    bnf[ng].append(nnode)
        f += 2


def solve(text: str) -> int:
    """Solve a single 4x4 board from text (backwards-compatible helper)."""
    nums = [int(x) for x in text.split()]
    return solve_board(nums[:16])


def solve_text(text: str) -> str:
    """Solve 1 or more concatenated 4x4 boards (16 ints each) and return newline-joined answers."""
    nums = [int(x) for x in text.split()]
    n_boards = len(nums) // 16
    if n_boards == 0:
        return ""
    out = []
    for i in range(n_boards):
        board = nums[i * 16:(i + 1) * 16]
        out.append(str(solve_board(board)))
    return "\n".join(out) + "\n"


def main():
    in_dir = os.environ.get("MAKEFUN_INPUT_DIR") or "/input"
    out_dir = os.environ.get("MAKEFUN_OUTPUT_DIR") or "/output"

    in_file = None
    if os.path.isdir(in_dir):
        for name in sorted(os.listdir(in_dir)):
            if name.endswith(".in"):
                in_file = name
                break

    if in_file is not None:
        in_path = os.path.join(in_dir, in_file)
        with open(in_path, "r", encoding="utf-8") as f:
            data = f.read()
        result = solve_text(data)
        os.makedirs(out_dir, exist_ok=True)
        out_path = os.path.join(out_dir, in_file[:-3] + ".out")
        with open(out_path, "w", encoding="utf-8", newline="\n") as f:
            f.write(result)
    else:
        data = sys.stdin.read()
        result = solve_text(data)
        sys.stdout.write(result)


if __name__ == "__main__":
    main()

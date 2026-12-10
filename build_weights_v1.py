"""Hand-written weights for MinAtar Breakout, version 1. No training, no search.

Changes from v0, made after reading v0's death trace (see FREEZE.log):
  1. v0 stood still on the frame right after a paddle bounce, because a side
     hit makes the trail point the wrong way for one step. v1 reads the true
     heading on that frame from ball, trail and paddle together (unit GXH) and
     moves at once. One more action of slack per flight.
  2. The safe zone is two columns wide. While three or more steps remain, v1
     steers to the column nearer the centre. The ball's next return column is
     roughly the mirror image of where it was hit, so a central hit means a
     short trip next time.

Net: 400 -> 32 -> 32 -> 6, tanh. Every weight starts at zero. This file sets
the ones the policy needs. 12 of 32 units are used in layer 1, 12 of 32 in
layer 2.

Idea
----
One-hot inputs make any lookup table over the ball cell a linear function of
the input. So a layer-1 unit can compute
    tanh( table[ball cell] + g[trail cell] + h[paddle x] ).

The ball moves one cell diagonally per step. Its heading is ball minus trail.
For each of the four headings, a table gives the column where the ball will be
when it is next on row 8 heading down (the catch row). Layer 1 compares that
column with the paddle. Layer 2 picks the comparison that matches the actual
heading. The output layer turns that into left / right / stay.

Catch rule from the game source: the ball at row 8 heading down survives if the
paddle, after moving, sits on the ball's column or on the column the ball is
about to enter. So the safe zone is those two columns, and the policy stops
anywhere inside it. A repeated (sticky) action then overshoots from one safe
column into the other.
"""
import hashlib
import sys

import numpy as np

PADDLE, BALL, TRAIL, BRICK = 0, 1, 2, 3
N_IN, N_H, N_OUT = 400, 32, 6
A_NOOP, A_LEFT, A_RIGHT = 0, 1, 3

BETA = 8.0   # sharpness, layers 1 and 2. Smallest margin is 0.5 -> tanh(4) = 0.9993
K = 20.0     # output logit scale


def idx(y, x, ch):
    return (y * 10 + x) * 4 + ch


def steps_to_catch_row(heading_down, by):
    """Steps until the ball is observed on row 8 heading down."""
    if heading_down:
        return 8 - by
    # Heading up. Assume it bounces off a brick on the next row once it is in
    # the brick band (rows 1-3), otherwise off row 3 when it reaches row 4.
    # Bounce costs one step in which the row does not change.
    return by + 1 if by >= 4 else 9 - by


def column_after(bx, sx, n):
    """Ball column after n steps with horizontal sign sx.

    Side walls: the ball stalls for one step at the wall, then reverses.
    Columns go 8, 9, 9, 8 on the right and 1, 0, 0, 1 on the left.
    """
    u = bx + sx * n
    if u > 9:
        u = 19 - u
    if u < 0:
        u = -1 - u
    assert 0 <= u <= 9, (bx, sx, n, u)
    return u


def build():
    W1 = np.zeros((N_H, N_IN)); b1 = np.zeros(N_H)
    W2 = np.zeros((N_H, N_H)); b2 = np.zeros(N_H)
    W3 = np.zeros((N_OUT, N_H)); b3 = np.zeros(N_OUT)

    # ---- layer 1: heading gates ---------------------------------------
    GX, GY, HIT, GXH = 0, 1, 2, 3

    # GX > 0: heading right. GX < 0: heading left.
    # ball_x - trail_x, plus a half-step nudge at the walls. When the ball has
    # just stalled at a wall, ball_x == trail_x and it is leaving the wall.
    for y in range(10):
        for x in range(10):
            nudge = 0.5 if x == 0 else (-0.5 if x == 9 else 0.0)
            W1[GX, idx(y, x, BALL)] = BETA * (x + nudge)
            W1[GX, idx(y, x, TRAIL)] = -BETA * x

    # GY > 0: heading down. GY < 0: heading up.
    # ball_y - trail_y. Same row means a bounce just happened: off the paddle
    # on row 8 (now heading up), off a brick or the ceiling elsewhere (treated
    # as heading down).
    for y in range(10):
        for x in range(10):
            nudge = -0.5 if y == 8 else 0.5
            W1[GY, idx(y, x, BALL)] = BETA * (y + nudge)
            W1[GY, idx(y, x, TRAIL)] = -BETA * y

    # HIT > 0: ball and trail both on row 8. Paddle bounce just happened.
    for x in range(10):
        W1[HIT, idx(8, x, BALL)] = BETA
        W1[HIT, idx(8, x, TRAIL)] = BETA
    b1[HIT] = -1.5 * BETA

    # GXH: horizontal heading on the paddle-bounce frame only.
    #   q = 2*(ball_x - paddle_x) - (ball_x - trail_x) + wall nudge
    # Direct hit: paddle is on the trail column, q = d (true heading).
    # Side hit:   paddle is on the ball column,  q = -d (heading reversed).
    # Hit in a corner: all three share a column, the nudge decides.
    for x in range(10):
        nudge = 0.5 if x == 0 else (-0.5 if x == 9 else 0.0)
        W1[GXH, idx(8, x, BALL)] = BETA * (x + nudge)
        W1[GXH, idx(8, x, TRAIL)] = BETA * x
        W1[GXH, idx(9, x, PADDLE)] = -2 * BETA * x

    # ---- layer 1: paddle vs predicted safe zone, one pair per heading --
    # headings: (down?, horizontal sign)
    headings = [(True, +1), (True, -1), (False, +1), (False, -1)]
    need_right = {}   # unit > 0 when paddle is left of the safe zone
    need_left = {}    # unit > 0 when paddle is right of the safe zone
    unit = 4
    for h in headings:
        down, sx = h
        r_unit, l_unit = unit, unit + 1
        unit += 2
        need_right[h], need_left[h] = r_unit, l_unit
        for by in range(9):            # ball never sits on row 9
            n = steps_to_catch_row(down, by)
            for bx in range(10):
                c0 = column_after(bx, sx, n)        # ball column on the catch row
                c1 = column_after(bx, sx, n + 1)    # column it enters next
                lo, hi = min(c0, c1), max(c0, c1)
                if n >= 3:
                    # time to spare: aim for the zone column nearer the centre
                    # (tie goes to c0, the direct hit)
                    pref = c0 if abs(c0 - 4.5) <= abs(c1 - 4.5) else c1
                    lo = hi = pref
                W1[r_unit, idx(by, bx, BALL)] = BETA * (lo - 0.5)
                W1[l_unit, idx(by, bx, BALL)] = BETA * (-hi - 0.5)
        for px in range(10):
            W1[r_unit, idx(9, px, PADDLE)] = -BETA * px
            W1[l_unit, idx(9, px, PADDLE)] = BETA * px

    # ---- layer 2: AND gates ---------------------------------------------
    # heading down:            comparison AND GX matches AND GY > 0
    # heading up, normal:      comparison AND GX matches AND GY < 0 AND not HIT
    # heading up, bounce frame: comparison AND GXH matches AND HIT
    GO_RIGHT, GO_LEFT = [], []
    u2 = 0
    for h in headings:
        down, sx = h
        for src, bucket in ((need_right[h], GO_RIGHT), (need_left[h], GO_LEFT)):
            if down:
                W2[u2, src] = BETA; W2[u2, GX] = BETA * sx; W2[u2, GY] = BETA
                b2[u2] = -2.5 * BETA
                bucket.append(u2); u2 += 1
            else:
                W2[u2, src] = BETA; W2[u2, GX] = BETA * sx; W2[u2, GY] = -BETA
                W2[u2, HIT] = -BETA
                b2[u2] = -3.5 * BETA
                bucket.append(u2); u2 += 1
                W2[u2, src] = BETA; W2[u2, GXH] = BETA * sx; W2[u2, HIT] = BETA
                b2[u2] = -2.5 * BETA
                bucket.append(u2); u2 += 1

    # ---- output ---------------------------------------------------------
    # Six GO units per side. At most one of the twelve is on. Off = -1, on = +1.
    for j in GO_RIGHT:
        W3[A_RIGHT, j] = K / 2
    for j in GO_LEFT:
        W3[A_LEFT, j] = K / 2
    b3[A_RIGHT] = 2.5 * K     # none on: -K/2. one on: +K/2
    b3[A_LEFT] = 2.5 * K
    b3[A_NOOP] = 0.0
    for a in (2, 4, 5):       # up / down / fire do nothing in Breakout
        b3[a] = -2 * K

    return dict(W1=W1, b1=b1, W2=W2, b2=b2, W3=W3, b3=b3)


def digest(p):
    h = hashlib.sha256()
    for k in ("W1", "b1", "W2", "b2", "W3", "b3"):
        h.update(np.ascontiguousarray(p[k], dtype=np.float64).tobytes())
    return h.hexdigest()


if __name__ == "__main__":
    out = sys.argv[1] if len(sys.argv) > 1 else "weights_v1.npz"
    p = build()
    np.savez(out, **p)
    total = sum(v.size for v in p.values())
    nonzero = sum(int(np.count_nonzero(v)) for v in p.values())
    print(f"{out} params={total} nonzero={nonzero} sha256={digest(p)}")

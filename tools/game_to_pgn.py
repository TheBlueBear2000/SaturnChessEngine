#!/usr/bin/env python3
"""Convert a chess game in JSON (startFen + UCI moves) to PGN. Standard library only.

Usage: python json_to_pgn.py game.json [game.pgn]
"""

import json
import sys
import textwrap
from pathlib import Path

START_FEN = "rnbqkbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKBNR w KQkq - 0 1"
FILES = "abcdefgh"
ORTHOGONAL = [(1, 0), (-1, 0), (0, 1), (0, -1)]
DIAGONAL = [(1, 1), (1, -1), (-1, 1), (-1, -1)]
KNIGHT = [(1, 2), (2, 1), (2, -1), (1, -2), (-1, -2), (-2, -1), (-2, 1), (-1, 2)]
SLIDERS = {"R": ORTHOGONAL, "B": DIAGONAL, "Q": ORTHOGONAL + DIAGONAL}
STEPPERS = {"N": KNIGHT, "K": ORTHOGONAL + DIAGONAL}


# A position is (board, turn, castling, en_passant).
# board is a dict {(file, rank): piece}; uppercase pieces are White.


def square(name):
    return FILES.index(name[0]), int(name[1]) - 1


def name_of(sq):
    return FILES[sq[0]] + str(sq[1] + 1)


def colour(piece):
    return "w" if piece.isupper() else "b"


def on_board(f, r):
    return 0 <= f < 8 and 0 <= r < 8


def parse_fen(fen):
    placement, turn, castling, ep = fen.split()[:4]
    board = {}
    for r, row in enumerate(reversed(placement.split("/"))):
        f = 0
        for char in row:
            if char.isdigit():
                f += int(char)
            else:
                board[f, r] = char
                f += 1
    return board, turn, castling, None if ep == "-" else square(ep)


def attacked(board, target, by):
    """Is the target square attacked by the side `by`?"""
    for (f, r), piece in board.items():
        if colour(piece) != by:
            continue
        kind = piece.upper()
        df, dr = target[0] - f, target[1] - r
        if kind == "P":
            if abs(df) == 1 and dr == (1 if by == "w" else -1):
                return True
        elif kind in STEPPERS:
            if (df, dr) in STEPPERS[kind]:
                return True
        else:
            for sf, sr in SLIDERS[kind]:
                x, y = f + sf, r + sr
                while on_board(x, y):
                    if (x, y) == target:
                        return True
                    if (x, y) in board:
                        break
                    x, y = x + sf, y + sr
    return False


def in_check(board, side):
    king = "K" if side == "w" else "k"
    where = next(sq for sq, piece in board.items() if piece == king)
    return attacked(board, where, "b" if side == "w" else "w")


def pseudo_moves(position):
    """Yield (from, to, promotion), ignoring whether the king is left in check."""
    board, turn, castling, ep = position
    enemy = "b" if turn == "w" else "w"
    for (f, r), piece in list(board.items()):
        if colour(piece) != turn:
            continue
        kind, start = piece.upper(), (f, r)
        if kind == "P":
            step = 1 if turn == "w" else -1
            targets = []
            if (f, r + step) not in board:
                targets.append((f, r + step))
                home = 1 if turn == "w" else 6
                if r == home and (f, r + 2 * step) not in board:
                    targets.append((f, r + 2 * step))
            for to in ((f - 1, r + step), (f + 1, r + step)):
                if to == ep or (to in board and colour(board[to]) == enemy):
                    targets.append(to)
            for to in targets:
                for promo in ("qrbn" if to[1] in (0, 7) else [""]):
                    yield start, to, promo
            continue

        for sf, sr in SLIDERS.get(kind, STEPPERS.get(kind)):
            x, y = f + sf, r + sr
            while on_board(x, y):
                if (x, y) not in board or colour(board[x, y]) == enemy:
                    yield start, (x, y), ""
                if (x, y) in board or kind in STEPPERS:
                    break
                x, y = x + sf, y + sr

        if kind == "K":
            rank = 0 if turn == "w" else 7
            rook = "R" if turn == "w" else "r"
            # flag, rook file, must be empty, must not be attacked, king's target
            for flag, rook_file, empty, safe, to_file in (
                ("K", 7, (5, 6), (4, 5, 6), 6),
                ("Q", 0, (1, 2, 3), (4, 3, 2), 2),
            ):
                if turn == "b":
                    flag = flag.lower()
                if (
                    flag in castling
                    and start == (4, rank)
                    and board.get((rook_file, rank)) == rook
                    and not any((x, rank) in board for x in empty)
                    and not any(attacked(board, (x, rank), enemy) for x in safe)
                ):
                    yield start, (to_file, rank), ""


def apply_move(position, move):
    board, turn, castling, ep = position
    start, to, promo = move
    board = dict(board)
    piece = board.pop(start)

    if piece.upper() == "P" and to == ep:
        del board[to[0], start[1]]  # en passant capture
    if piece.upper() == "K" and abs(to[0] - start[0]) == 2:
        rook_from, rook_to = (7, 5) if to[0] == 6 else (0, 3)
        board[rook_to, start[1]] = board.pop((rook_from, start[1]))

    board[to] = (promo.upper() if turn == "w" else promo) if promo else piece

    # Moving from or onto these squares removes the matching castling rights
    lost = {
        (4, 0): "KQ",
        (7, 0): "K",
        (0, 0): "Q",
        (4, 7): "kq",
        (7, 7): "k",
        (0, 7): "q",
    }
    for sq in (start, to):
        for flag in lost.get(sq, ""):
            castling = castling.replace(flag, "")

    new_ep = None
    if piece.upper() == "P" and abs(to[1] - start[1]) == 2:
        new_ep = (start[0], (start[1] + to[1]) // 2)
    return board, "b" if turn == "w" else "w", castling, new_ep


def legal_moves(position):
    turn = position[1]
    return [
        m
        for m in pseudo_moves(position)
        if not in_check(apply_move(position, m)[0], turn)
    ]


def to_san(position, move, legal):
    board, _, _, ep = position
    start, to, promo = move
    kind = board[start].upper()

    if kind == "K" and abs(to[0] - start[0]) == 2:
        san = "O-O" if to[0] == 6 else "O-O-O"
    else:
        capture = to in board or (kind == "P" and to == ep)
        if kind == "P":
            san = FILES[start[0]] if capture else ""
        else:
            san = kind
            rivals = [
                s
                for s, t, _ in legal
                if t == to and s != start and board[s] == board[start]
            ]
            if rivals:
                if all(s[0] != start[0] for s in rivals):
                    san += FILES[start[0]]
                elif all(s[1] != start[1] for s in rivals):
                    san += str(start[1] + 1)
                else:
                    san += name_of(start)
        san += ("x" if capture else "") + name_of(to)
        if promo:
            san += "=" + promo.upper()

    after = apply_move(position, move)
    if in_check(after[0], after[1]):
        san += "+" if legal_moves(after) else "#"
    return san


def json_to_pgn(data):
    fen = data.get("startFen", START_FEN)
    position = parse_fen(fen)
    fields = fen.split()
    number = int(fields[5]) if len(fields) > 5 else 1

    tokens = []
    for ply, uci in enumerate(data["moves"], start=1):
        legal = legal_moves(position)
        move = next(
            (m for m in legal if name_of(m[0]) + name_of(m[1]) + m[2] == uci.lower()),
            None,
        )
        if move is None:
            raise ValueError(f"Illegal move {uci!r} at ply {ply}")

        turn = position[1]
        if turn == "w":
            tokens.append(f"{number}.")
        elif ply == 1:
            tokens.append(f"{number}...")
        tokens.append(to_san(position, move, legal))
        if turn == "b":
            number += 1
        position = apply_move(position, move)

    # Only checkmate and stalemate are detected; otherwise the result is "*"
    result = "*"
    if not legal_moves(position):
        if in_check(position[0], position[1]):
            result = "0-1" if position[1] == "w" else "1-0"
        else:
            result = "1/2-1/2"

    white, black = data.get("whitePlayer", {}), data.get("blackPlayer", {})
    headers = {
        "Event": "?",
        "Site": "?",
        "Date": "????.??.??",
        "Round": "?",
        "White": white.get("name", "?"),
        "Black": black.get("name", "?"),
        "Result": result,
    }
    for side, player in (("White", white), ("Black", black)):
        if "isHuman" in player:
            headers[side + "Type"] = "human" if player["isHuman"] else "program"
    if fields[:4] != START_FEN.split()[:4]:
        headers.update(SetUp="1", FEN=fen)

    lines = []
    for key, value in headers.items():
        value = str(value).replace("\\", "\\\\").replace('"', '\\"')
        lines.append(f'[{key} "{value}"]')
    movetext = textwrap.fill(
        " ".join(tokens + [result]),
        width=79,
        break_long_words=False,
        break_on_hyphens=False,
    )
    return "\n".join(lines) + "\n\n" + movetext + "\n"


def main():
    if len(sys.argv) not in (2, 3):
        sys.exit(f"Usage: {sys.argv[0]} game.json [game.pgn]")
    source = Path(sys.argv[1])
    target = Path(sys.argv[2]) if len(sys.argv) == 3 else source.with_suffix(".pgn")
    data = json.loads(source.read_text(encoding="utf-8"))
    target.write_text(json_to_pgn(data), encoding="utf-8")
    print(f"Wrote {target}")


if __name__ == "__main__":
    main()

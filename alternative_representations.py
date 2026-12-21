import saturn_shared as Shared
import numpy as np
from util import mask_to_bitmap

### HELPERS - NOT ACTUAL REPRESENTATIONS ###


def get_pieces(board, white):
    """Return (position, channel, value) for every piece of a colour."""
    offset = 0 if white else 6
    pieces = []

    for c, channel in enumerate(board.state[offset : offset + 6]):
        for pos in board.getMaskPositions(channel):
            pieces.append((pos, offset + c, VALUE_ORDER[c]))

    return pieces


def get_occupancy(board):
    """Return an 8x8 array containing the occupying channel, or -1."""
    occupancy = np.full((8, 8), -1, dtype=np.int8)

    for channel, mask in enumerate(board.state):
        for pos in board.getMaskPositions(mask):
            occupancy[pos.rank, pos.file.value] = channel

    return occupancy


def get_attackers(board, target, white):
    """
    Return all pieces of a colour geometrically attacking target.

    Unlike posAttackedBy, this explicitly handles each piece type.
    """
    attackers = []
    occupancy = get_occupancy(board)

    for pos, channel, value in get_pieces(board, white):
        dx = target.file.value - pos.file.value
        dy = target.rank - pos.rank

        piece_type = channel % 6

        if piece_type == 0:  # Pawn
            direction = 1 if white else -1
            attacks = abs(dx) == 1 and dy == direction

        elif piece_type == 1:  # Rook
            attacks = dx == 0 or dy == 0

        elif piece_type == 2:  # Knight
            attacks = sorted((abs(dx), abs(dy))) == [1, 2]

        elif piece_type == 3:  # Bishop
            attacks = abs(dx) == abs(dy) and dx != 0

        elif piece_type == 4:  # Queen
            attacks = dx == 0 or dy == 0 or (abs(dx) == abs(dy) and dx != 0)

        else:  # King
            attacks = max(abs(dx), abs(dy)) == 1

        if not attacks:
            continue

        # Check whether a sliding piece has an unobstructed path.
        if piece_type in (1, 3, 4):
            steps = max(abs(dx), abs(dy))
            step_x = 0 if dx == 0 else dx // steps
            step_y = 0 if dy == 0 else dy // steps

            blocked = False

            for i in range(1, steps):
                x = pos.file.value + i * step_x
                y = pos.rank + i * step_y

                if occupancy[y, x] != -1:
                    blocked = True
                    break

            if blocked:
                continue

        attackers.append((pos, channel, value))

    return attackers


def get_king(board, white):
    """Return the king position for a colour."""
    channel = board.state[5 if white else 11]
    positions = board.getMaskPositions(channel)

    if not positions:
        return None

    return positions[0]


def square_is_attacked(board, pos, white):
    return len(get_attackers(board, pos, white)) > 0


def empty_square(board, rank, file):
    if not (0 <= rank < 8 and 0 <= file < 8):
        return False

    return all(
        not (
            channel
            & board.positionToMask(Shared.Position(Shared.File(file), rank, True))
        )
        for channel in board.state
    )


def get_piece_at(board, rank, file):
    """Return channel of occupying piece, or None."""
    if not (0 <= rank < 8 and 0 <= file < 8):
        return None

    pos = Shared.Position(Shared.File(file), rank, True)
    return board.identifyChannelFromPos(pos)


# Get all attackers
def get_all_attackers(board, check_white_pieces, ignore_interference=False):
    attack_map = np.empty((8, 8), dtype=object)
    for rank in range(8):
        for file in Shared.File:
            pos = Shared.Position(file, rank, fromPositionParts=True)
            attack_map[rank][file.value] = board.posAttackedBy(
                pos,
                check_white_pieces=check_white_pieces,
                ignore_interference=ignore_interference,
            )
    return attack_map


def count_attackers(attack_map):
    return np.array(
        [[len(cell) for cell in row] for row in attack_map], dtype=np.float32
    )


# Control heatmap
def control_heatmap(board, check_white_pieces):
    return count_attackers(get_all_attackers(board, check_white_pieces))


# Beam heatmap
def beam_heatmap(board, check_white_pieces):
    return count_attackers(
        get_all_attackers(board, check_white_pieces, ignore_interference=True)
    )


# Value order for material heatmap, corresponding to channel order
# King value is 40, 1 higher than the combined value of all pieces
VALUE_ORDER = [1, 5, 3, 3, 9, 40]


def material_heatmap(board, check_white_pieces, lowest_value_only):
    heatmap = np.zeros((8, 8))
    attackers = get_all_attackers(board, check_white_pieces, ignore_interference=True)
    for rank in range(8):
        for file in Shared.File:
            values = []
            for attacker in attackers[rank][file.value]:
                values.append(VALUE_ORDER[board.identifyChannelFromPos(attacker) % 6])
            if lowest_value_only and len(values) > 0:
                heatmap[rank][file.value] = min(values)
            else:
                heatmap[rank][file.value] = sum(values)
    return heatmap


def material_values(board):
    scores = [0, 0]
    for i, channels in enumerate([board.state[:6], board.state[6:]]):
        for c, channel in enumerate(channels):
            num_pieces = 0
            while channel:
                channel = channel & (channel - 1)
                num_pieces += 1
            scores[i] += num_pieces * VALUE_ORDER[c]
    return scores


def board_control(board, squares_controlled):
    total_control = 0
    heatmap = combined_control_heatmap(board)
    for control in np.nditer(heatmap):
        if squares_controlled:
            total_control += int(control > 0)
            total_control -= int(control < 0)
        else:
            total_control += control
    return total_control


def find_defended_and_under_defended_pieces(board):
    defended_pieces = []
    undefended_pieces = []
    control = combined_control_heatmap(board)[0]
    for col, channels in enumerate([board.state[:6], board.state[6:]]):
        defended_pieces.append([])
        undefended_pieces.append([])
        for c, channel in enumerate(channels):
            for position in board.getMaskPositions(channel):
                if (
                    control[position.rank][position.file.value] * (1 + (int(col) * -2))
                    > 0
                ):
                    defended_pieces[col].append(VALUE_ORDER[c])
                else:
                    undefended_pieces[col].append(VALUE_ORDER[c])

    return defended_pieces, undefended_pieces


##############################
### ACTUAL REPRESENTATIONS ###
##############################


# Returns 2 channels
def seperate_control_heatmap(board):
    return [control_heatmap(board, True), control_heatmap(board, False)]


# Returns 1 channel
def combined_control_heatmap(board):
    return [control_heatmap(board, True) - control_heatmap(board, False)]


# Returns 2 channels
def seperate_beam_heatmap(board):
    return [beam_heatmap(board, True), beam_heatmap(board, False)]


# Returns 1 channel
def combined_beam_heatmap(board):
    return [beam_heatmap(board, True) - beam_heatmap(board, False)]


# Returns 2 channels
def lowest_material_heatmap(board):
    return [
        material_heatmap(board, True, lowest_value_only=True),
        material_heatmap(board, False, lowest_value_only=True),
    ]


# Returns 2 channels
def separate_total_material_heatmap(board):
    return [
        material_heatmap(board, True, lowest_value_only=False),
        material_heatmap(board, False, lowest_value_only=False),
    ]


# Returns 1 channel
def combined_total_material_heatmap(board):
    return [
        material_heatmap(board, True, lowest_value_only=False)
        - material_heatmap(board, False, lowest_value_only=False)
    ]


# Returns 1 value
def material_diff(board):
    scores = material_values(board)
    return scores[0] - scores[1]


# Returns 1 value
# A measure of game progress. The lower the value, the later in the game
def total_material(board):
    return sum(material_values(board))


# Returns 1 value
def squares_control_diff(board):
    return board_control(board, True)


# Returns 1 value
def total_control_diff(board):  # A measure of activity difference
    return board_control(board, False)


# Returns 14 values
def pp3wide(board):
    out = []
    for channel in (board.state[0], board.state[6]):
        pawns = board.getMaskPositions(channel)
        for n in range(7):
            if any(
                p1.file.value == n and p2.file.value == n + 1
                for p1 in pawns
                for p2 in pawns
            ):
                out.append(1)
            else:
                out.append(0)
    return out


# Returns 2 values 0-8
def king_escape_squares(board):
    out = []
    for king in [
        board.getMaskPositions(board.state[5])[0],
        board.getMaskPositions(board.state[11])[0],
    ]:
        escape_squares = 0
        for rel in [
            (-1, -1),
            (-1, 0),
            (-1, 1),
            (0, -1),
            (0, 1),
            (1, -1),
            (1, 0),
            (1, 1),
        ]:
            coords = (king.rank + rel[0], king.file.value + rel[1])
            if coords[0] < 0 or coords[0] > 7 or coords[1] < 0 or coords[1] > 7:
                continue
            new_position = Shared.Position(Shared.File(coords[1]), coords[0], True)
            legal, _ = board.moveLegal(f"{king}{new_position}")
            escape_squares += int(legal)
        out.append(escape_squares)
    return out


# Returns 4 values (for each colour, how many pieces are defended and how many are under-defended)
def piece_defence_num(board):
    defended, undefended = find_defended_and_under_defended_pieces(board)
    return [len(defended[0]), len(undefended[0]), len(defended[1]), len(undefended[1])]


# Returns 4 values (for each colour, total material value defended and under-defended)
def piece_defence_material(board):
    defended, undefended = find_defended_and_under_defended_pieces(board)
    return [sum(defended[0]), sum(undefended[0]), sum(defended[1]), sum(undefended[1])]


# HELPER for next function
def is_passed(pawn, opposing_pawns, direction):
    for enemy in opposing_pawns:
        # Check whether the opposing pawn is on the same or adjacent file
        if abs(pawn.file.value - enemy.file.value) > 1:
            continue

        # Check whether the opposing pawn is ahead
        if direction * (enemy.rank - pawn.rank) > 0:
            return False

    return True


# Returns 2 heatmaps
def passed_pawn_map(board):
    white_pawns = board.getMaskPositions(board.state[0])
    black_pawns = board.getMaskPositions(board.state[6])

    white_passers = [pawn for pawn in white_pawns if is_passed(pawn, black_pawns, 1)]
    black_passers = [pawn for pawn in black_pawns if is_passed(pawn, white_pawns, -1)]

    heatmaps = [np.zeros((8, 8), dtype=np.float32) for _ in range(2)]
    for col, passers in enumerate((white_passers, black_passers)):
        for pawn in passers:
            heatmaps[col][pawn.rank, pawn.file.value] = 1

    return heatmaps


# Returns 12 values - for mobility of each piece type
def mobility_by_piece_type(board):
    out = []

    for white in (True, False):
        counts = [0] * 6

        for pos, channel, _ in get_pieces(board, white):
            piece_type = channel % 6

            for rank in range(8):
                for file in range(8):
                    target = Shared.Position(Shared.File(file), rank, True)

                    if target == pos:
                        continue

                    dx = file - pos.file.value
                    dy = rank - (pos.rank)

                    if get_piece_at(board, rank, file) is not None:
                        occupied = get_piece_at(board, rank, file)
                        if occupied // 6 == channel // 6:
                            continue

                    legal = False

                    if piece_type == 0:
                        direction = 1 if white else -1

                        if dx == 0 and dy == direction:
                            legal = empty_square(board, rank, file)

                        elif abs(dx) == 1 and dy == direction:
                            legal = get_piece_at(board, rank, file) is not None

                    elif piece_type == 1:
                        legal = board.rookCanMoveToPos(
                            pos, target, flip=(board.whiteMove != white)
                        )

                    elif piece_type == 2:
                        legal = sorted((abs(dx), abs(dy))) == [1, 2]

                    elif piece_type == 3:
                        legal = board.bishopCanMoveToPos(
                            pos, target, flip=(board.whiteMove != white)
                        )

                    elif piece_type == 4:
                        legal = board.rookCanMoveToPos(
                            pos, target, flip=(board.whiteMove != white)
                        ) or board.bishopCanMoveToPos(
                            pos, target, flip=(board.whiteMove != white)
                        )

                    elif piece_type == 5:
                        legal = max(abs(dx), abs(dy)) == 1

                    if legal:
                        counts[piece_type] += 1

        out.extend(counts)

    return out


# Returns 2 heatmaps
def hanging_pieces_heatmap(board):
    heatmaps = [np.zeros((8, 8), dtype=np.float32), np.zeros((8, 8), dtype=np.float32)]

    for colour, white in enumerate((True, False)):
        for pos, channel, value in get_pieces(board, white):
            enemy_attackers = get_attackers(board, pos, not white)
            friendly_defenders = get_attackers(board, pos, white)

            if enemy_attackers and not friendly_defenders:
                heatmaps[colour][pos.rank, pos.file.value] = value

    return heatmaps


# Returns 2 heatmaps - only detects absolute pins (to king)
def pin_heatmap(board):
    heatmaps = [np.zeros((8, 8), dtype=np.float32), np.zeros((8, 8), dtype=np.float32)]

    directions = [(0, 1), (0, -1), (1, 0), (-1, 0), (1, 1), (1, -1), (-1, 1), (-1, -1)]

    for colour, white in enumerate((True, False)):
        king = get_king(board, white)

        if king is None:
            continue

        for dx, dy in directions:
            blocker = None

            for distance in range(1, 8):
                x = king.file.value + dx * distance
                y = king.rank + dy * distance

                if not (0 <= x < 8 and 0 <= y < 8):
                    break

                channel = get_piece_at(board, y, x)

                if channel is None:
                    continue

                if blocker is None:
                    if channel // 6 == colour:
                        blocker = (x, y, channel)
                    else:
                        break

                else:
                    if channel // 6 != colour:
                        piece_type = channel % 6

                        orthogonal = dx == 0 or dy == 0
                        diagonal = abs(dx) == abs(dy)

                        slider = (
                            piece_type == 4
                            or (piece_type == 1 and orthogonal)
                            or (piece_type == 3 and diagonal)
                        )

                        if slider:
                            x, y, pinned_channel = blocker

                            heatmaps[colour][y, x] = VALUE_ORDER[pinned_channel % 6]

                    break

    return heatmaps


# Returns 2 heatmaps
def isolated_pawn_heatmap(board):
    heatmaps = [np.zeros((8, 8), dtype=np.float32), np.zeros((8, 8), dtype=np.float32)]

    for colour, white in enumerate((True, False)):
        pawns = [
            pos
            for pos, _, _ in get_pieces(board, white)
            if board.identifyChannelFromPos(pos) % 6 == 0
        ]

        files = {p.file.value for p in pawns}

        for pawn in pawns:
            f = pawn.file.value

            if f - 1 not in files and f + 1 not in files:
                heatmaps[colour][pawn.rank, f] = 1

    return heatmaps


# Returns 2 heatmaps
def doubled_pawn_heatmap(board):
    heatmaps = [np.zeros((8, 8), dtype=np.float32), np.zeros((8, 8), dtype=np.float32)]

    for colour, white in enumerate((True, False)):
        pawns = [
            pos
            for pos, _, _ in get_pieces(board, white)
            if board.identifyChannelFromPos(pos) % 6 == 0
        ]

        file_counts = {}

        for pawn in pawns:
            f = pawn.file.value
            file_counts[f] = file_counts.get(f, 0) + 1

        for pawn in pawns:
            if file_counts[pawn.file.value] > 1:
                heatmaps[colour][pawn.rank, pawn.file.value] = 1

    return heatmaps


# Returns 2 channels
def pawn_protection_heatmap(board):
    heatmaps = [np.zeros((8, 8), dtype=np.float32), np.zeros((8, 8), dtype=np.float32)]

    for colour, white in enumerate((True, False)):
        pawns = [
            pos
            for pos, _, _ in get_pieces(board, white)
            if board.identifyChannelFromPos(pos) % 6 == 0
        ]

        direction = 1 if white else -1

        for pawn in pawns:
            for df in (-1, 1):
                f = pawn.file.value + df
                r = pawn.rank + direction

                if 0 <= f < 8 and 0 <= r < 8:
                    heatmaps[colour][r, f] += 1

    return heatmaps


# Returns 2 heatmaps
def outpost_heatmap(board):
    heatmaps = [np.zeros((8, 8), dtype=np.float32), np.zeros((8, 8), dtype=np.float32)]

    for colour, white in enumerate((True, False)):
        direction = 1 if white else -1

        pawns = [
            pos for pos, channel, _ in get_pieces(board, white) if channel % 6 == 0
        ]

        enemy_pawns = [
            pos for pos, channel, _ in get_pieces(board, not white) if channel % 6 == 0
        ]

        for pos, channel, value in get_pieces(board, white):
            if channel % 6 not in (2, 3):
                continue

            # Check pawn support.
            supported = any(
                abs(pawn.file.value - pos.file.value) == 1
                and pawn.rank == pos.rank - direction
                for pawn in pawns
            )

            # Check whether enemy pawns can attack the square.
            pawn_attackable = any(
                abs(pawn.file.value - pos.file.value) == 1
                and pawn.rank == pos.rank + direction
                for pawn in enemy_pawns
            )

            if supported and not pawn_attackable:
                heatmaps[colour][pos.rank, pos.file.value] = value

    return heatmaps


# Returns 3 channels
def open_files(board):
    open_map = np.zeros((8, 8), dtype=np.float32)
    white_semi = np.zeros((8, 8), dtype=np.float32)
    black_semi = np.zeros((8, 8), dtype=np.float32)

    white_pawns = [p for p, c, _ in get_pieces(board, True) if c == 0]

    black_pawns = [p for p, c, _ in get_pieces(board, False) if c == 6]

    for file in range(8):
        has_white = any(p.file.value == file for p in white_pawns)
        has_black = any(p.file.value == file for p in black_pawns)

        for rank in range(8):
            if not has_white and not has_black:
                open_map[rank, file] = 1

            elif not has_white:
                white_semi[rank, file] = 1

            elif not has_black:
                black_semi[rank, file] = 1

    return [open_map, white_semi, black_semi]


# Returns 2 channels
def king_distance_heatmap(board):
    heatmaps = []

    for white in (True, False):
        heatmap = np.zeros((8, 8), dtype=np.float32)
        king = get_king(board, white)

        if king is None:
            heatmaps.append(heatmap)
            continue

        for rank in range(8):
            for file in range(8):
                heatmap[rank, file] = max(
                    abs(rank - (king.rank)), abs(file - king.file.value)
                )

        heatmaps.append(heatmap)

    return heatmaps

import saturn_shared as Shared
import alternative_representations as Reps
import torch


def _swap_halves(n):  # first n <-> last n
    return [((i + n) % (2 * n), 1) for i in range(2 * n)]


_SWAP2 = [(1, 1), (0, 1)]  # white plane <-> black plane
_NEG1 = [(0, -1)]  # white-minus-black plane: negate
_KEEP1 = [(0, 1)]

CHANNEL_FLIP = {
    "seperate_control_heatmap": _SWAP2,
    "combined_control_heatmap": _NEG1,
    "seperate_beam_heatmap": _SWAP2,
    "combined_beam_heatmap": _NEG1,
    "lowest_material_heatmap": _SWAP2,
    "separate_total_material_heatmap": _SWAP2,
    "combined_total_material_heatmap": _NEG1,
    "passed_pawn_map": _SWAP2,
    "hanging_pieces_heatmap": _SWAP2,
    "pin_heatmap": _SWAP2,
    "isolated_pawn_heatmap": _SWAP2,
    "doubled_pawn_heatmap": _SWAP2,
    "pawn_protection_heatmap": _SWAP2,
    "outpost_heatmap": _SWAP2,
    "open_files": [(0, 1), (2, 1), (1, 1)],  # open, white_semi <-> black_semi
    "king_distance_heatmap": _SWAP2,
}

VALUE_FLIP = {
    "material_diff": _NEG1,
    "total_material": _KEEP1,
    "squares_control_diff": _NEG1,
    "total_control_diff": _NEG1,
    "pp3wide": _swap_halves(7),
    "king_escape_squares": _SWAP2,
    "piece_defence_num": [(2, 1), (3, 1), (0, 1), (1, 1)],
    "piece_defence_material": [(2, 1), (3, 1), (0, 1), (1, 1)],
    "mobility_by_piece_type": _swap_halves(6),
}


def build_flip_tables(channel_rep_names=(), value_rep_names=(), base_c=12, base_p=13):
    """Return (ch_src, ch_sign, p_src, p_sign). Order must match the order
    channel_reps / value_reps are evaluated in (it does: both keep config order)."""
    ch = [(c, 1) for c in range(base_c)]
    p = [(i, 1) for i in range(base_p)]
    # base channels: the colour swap, applied in network.py's COLOR_SWAP order
    ch = [(c, 1) for c in list(range(6, 12)) + list(range(6))]
    p[0:4] = [(2, 1), (3, 1), (0, 1), (1, 1)]  # castling swap

    off = base_c
    for n in channel_rep_names:
        spec = CHANNEL_FLIP[n]  # KeyError = rep missing a flip rule (good)
        ch += [(off + s, sg) for s, sg in spec]
        off += len(spec)
    off = base_p
    for n in value_rep_names:
        spec = VALUE_FLIP[n]
        p += [(off + s, sg) for s, sg in spec]
        off += len(spec)

    return (
        torch.tensor([s for s, _ in ch], dtype=torch.long),
        torch.tensor([g for _, g in ch], dtype=torch.float32),
        torch.tensor([s for s, _ in p], dtype=torch.long),
        torch.tensor([g for _, g in p], dtype=torch.float32),
    )


def reps_strings_to_functions(rep_strings):
    functions = []
    for rep in rep_strings:
        match rep:
            case "seperate_control_heatmap":
                functions.append(Reps.seperate_control_heatmap)
            case "combined_control_heatmap":
                functions.append(Reps.combined_control_heatmap)
            case "seperate_beam_heatmap":
                functions.append(Reps.seperate_beam_heatmap)
            case "combined_beam_heatmap":
                functions.append(Reps.combined_beam_heatmap)
            case "lowest_material_heatmap":
                functions.append(Reps.lowest_material_heatmap)
            case "separate_total_material_heatmap":
                functions.append(Reps.separate_total_material_heatmap)
            case "combined_total_material_heatmap":
                functions.append(Reps.combined_total_material_heatmap)
            case "material_diff":
                functions.append(Reps.material_diff)
            case "total_material":
                functions.append(Reps.total_material)
            case "squares_control_diff":
                functions.append(Reps.squares_control_diff)
            case "total_control_diff":
                functions.append(Reps.total_control_diff)
            case "pp3wide":
                functions.append(Reps.pp3wide)
            case "king_escape_squares":
                functions.append(Reps.king_escape_squares)
            case "piece_defence_num":
                functions.append(Reps.piece_defence_num)
            case "piece_defence_material":
                functions.append(Reps.piece_defence_material)
            case "passed_pawn_map":
                functions.append(Reps.passed_pawn_map)
            case "mobility_by_piece_type":
                functions.append(Reps.mobility_by_piece_type)
            case "hanging_pieces_heatmap":
                functions.append(Reps.hanging_pieces_heatmap)
            case "pin_heatmap":
                functions.append(Reps.pin_heatmap)
            case "isolated_pawn_heatmap":
                functions.append(Reps.isolated_pawn_heatmap)
            case "doubled_pawn_heatmap":
                functions.append(Reps.doubled_pawn_heatmap)
            case "pawn_protection_heatmap":
                functions.append(Reps.pawn_protection_heatmap)
            case "outpost_heatmap":
                functions.append(Reps.outpost_heatmap)
            case "open_files":
                functions.append(Reps.open_files)
            case "king_distance_heatmap":
                functions.append(Reps.king_distance_heatmap)
    return functions


def count_channels_and_values_and_filter(reps):
    simulated_board = Shared.Board()
    channels = 12
    values = 13
    channel_reps = []
    value_reps = []
    for rep in reps:
        output = rep(simulated_board)
        if type(output[0]) == int:
            values += len(output)
            value_reps.append(rep)
        else:
            channels += len(output)
            channel_reps.append(rep)
    return channels, values, channel_reps, value_reps

import saturn_shared as Shared
import alternative_representations as Reps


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

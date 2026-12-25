import saturn_shared as saturn_shared
from network import SaturnNetwork
import tournament_helpers
from util import mask_to_bitmap

import json
import torch
from time import sleep
from pathlib import Path


class Engine:
    def __init__(self, silent=False, name="default/final_saturn_weights", reps=[]):
        self.silent = silent  # Do not print if silent
        self.board = saturn_shared.Board()

        with open(Path(__file__).resolve().parent / "allowed_moves.json", "r") as file:
            self.moves_list = json.load(file)

        # Load model according to reps
        all_reps = tournament_helpers.reps_strings_to_functions(reps)
        n_channels, n_params, self.channel_reps, self.param_reps = (
            tournament_helpers.count_channels_and_values_and_filter(all_reps)
        )
        self.model = SaturnNetwork(
            input_channels=CHANNELS_SIZE,
            n_params=PARAM_SIZE,
            channel_reps=[f.__name__ for f in self.channel_reps],
            value_reps=[f.__name__ for f in self.param_reps],
        )

        # Number of outputs is equal to the number of moves listed in allowed_moves
        self.model.load_state_dict(
            torch.load(
                Path(__file__).resolve().parent / f"models/{name}.pth",
                map_location=torch.device("cpu"),
            )
        )  # Load weights
        self.model.eval()  # Inference mode

    def playMove(self, move):
        self.board.update(move)
        if not self.silent:
            print(f"\nSATURN: Updated by playing move: {move}")
            print(self.board.render())

    def buildParams(self):
        p = self.board.getParams()
        castling = [int(c) for c in p["castling_rights"]]

        raw_ep = p["previousMovePawnPushedFile"]
        ep_file = 8 if raw_ep in (None, -1, 8) else raw_ep.value
        ep_onehot = [
            1.0 if ep_file == i else 0.0 for i in range(8)
        ]  # 8 = none -> all zeros

        return castling + [int(self.board.whiteMove)] + ep_onehot

    def decideMove(self):
        board = []
        # Translate bitboard numbers into 3D bitmap
        for channel in self.board.state:
            board.append(mask_to_bitmap(channel))

        # Add extra channels
        for channel_rep in self.channel_reps:
            board.extend(channel_rep(self.board))

        board = torch.tensor(board, dtype=torch.float32)
        board = board.unsqueeze(0)

        # Create params
        params = self.buildParams()
        for param_rep in self.param_reps:
            params.extend(param_rep(self.board))

        params = torch.tensor(params, dtype=torch.float32).unsqueeze(0)

        move_logits, promotion_logits = self.model(board, params)
        sorted_moves = torch.argsort(move_logits[0], descending=True)

        moves_discarded = 0
        for move_index in sorted_moves:
            move = self.moves_list[move_index.item()]
            legal, reason = self.board.moveLegal(move)
            if legal:  # Move is legal

                # Add promotion if needed
                startPos = saturn_shared.Position(move[0], move[1])
                channel_at_pos = self.board.identifyChannelFromPos(startPos)
                if (channel_at_pos == 0 and move[3] == "8") or (
                    channel_at_pos == 6 and move[3] == "1"
                ):
                    # Select promotion
                    move += ["q", "n", "b", "r"][
                        torch.argmax(promotion_logits[0]).item()
                    ]
                if not self.silent:
                    print(
                        f"\nSATURN: Decided on move: {move}. Discarded {moves_discarded} moves"
                    )
                return move.lower()  # Format to lowercase for server
            else:
                moves_discarded += 1
                # Attempted illegal moves can be logged here later

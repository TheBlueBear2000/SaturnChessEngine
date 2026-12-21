from saturn_shared import Board, Position
from saturn_engine import Engine
from alternative_representations import king_escape_squares

from pathlib import Path
import json

ROUND = 1
NUM_GAMES_EACH = 100

with open(
    Path(__file__).resolve().parent
    / f"representation_search/representation_search/{ROUND}.json",
    "r",
) as file:
    tournament_config = json.load(file)

with open(Path(__file__).resolve().parent / "allowed_moves.json", "r") as file:
    LEGAL_MOVES = json.load(file)


# Plays a game between two engines
def play_game(white_engine, black_engine):
    board = Board()
    old_board_states = []
    dry_moves_count = -1

    engines = (white_engine, black_engine)

    move_num = -1
    while True:
        move_num += 1
        dry_moves_count += 1
        col = move % 2

        game_state = board.getGameState()

        # Draw by 3 repetition or 75 moves no captures or pawn moves
        if old_board_states.count(game_state) > 1 or dry_moves_count > 75:
            return 0.5, 0.5

        old_board_states.append(game_state)

        has_legal_move = False
        for move in LEGAL_MOVES:
            if board.moveLegal(move):
                has_legal_move = True
                continue

        # Check for mates
        if not has_legal_move:
            king_pos = board.getMaskPositions(board.state[5 + (6 * col)])
            # Look for checkmate
            if board.posAttackedBy(king_pos, quitAtOne=True):
                if bool(col):
                    return 1, 0
                return 0, 1
            else:  # If no moves but not checked, then stalemate
                return 0.5, 0.5

        # If game isnt over, make move
        move = engines[col].decideMove()
        engines[col].playMove(move)
        board.update(move.lower())

        # Reset dry moves count if pawn moved or capture made
        start_pos_mask = board.positionToMask(Position(move[0], int(move[1])))
        end_pos_mask = board.positionToMask(Position(move[0], int(move[1])))

        # Make mask of all positions to test captures against
        all_pieces = 0
        for channel in game_state[0]:
            all_pieces |= channel

        if (game_state[0][6 * col] & start_pos_mask) or (all_pieces & end_pos_mask):
            dry_moves_count = -1


# Load competitors
competitors = []
for competitor in tournament_config["competitors"]:
    competitors.append(
        {
            "name": competitor["name"],
            "engine": Engine(
                silent=True, name=competitor["name"], reps=competitor["reps"]
            ),
            "score": 0,
        }
    )


for i, competitor1 in enumerate(competitors):
    # Ensure engines do not play against eachother twice, and never play against themself
    for competitor2 in competitors[i + 1 :]:

        competitor_1_total = 0
        competitor_2_total = 0

        for game_num in range(NUM_GAMES_EACH):
            if game_num < NUM_GAMES_EACH // 2:  # First half, engine 1 is white
                competitor_1_result, competitor_2_result = play_game(
                    competitors[competitor1]["engine"],
                    competitors[competitor2]["engine"],
                )
            else:  # Second half, engine 2 is white
                competitor_2_result, competitor_1_result = play_game(
                    competitors[competitor2]["engine"],
                    competitors[competitor1]["engine"],
                )
            competitor_1_total += competitor_1_result
            competitor_2_total += competitor_2_result

        competitors[competitor1]["score"] += competitor_1_result
        competitors[competitor2]["score"] += competitor_2_result

# Print results

for competitor in sorted(competitors, key=lambda c: c["score"], reverse=True):
    print(f'{competitor["name"]} : {competitor["score"]}')

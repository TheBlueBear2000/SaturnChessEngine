from train_hpc import main as train
from pathlib import Path
import json

ROUND = 1

with open(
    Path(__file__).resolve().parent
    / f"representation_search/tournaments_configs/{ROUND}.json",
    "r",
) as file:
    tournament_config = json.load(file)

# Train all models
for competitor in tournament_config["competitors"]:
    train(competitor["reps"], competitor["name"], verbose=False)

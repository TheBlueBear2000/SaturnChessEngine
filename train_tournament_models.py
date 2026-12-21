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
had_issues = False
for competitor in tournament_config["competitors"]:
    if not train(competitor["reps"], competitor["name"], verbose=False):
        had_issues = True
        print("Training ended due to time limit")
        break

if not had_issues:
    print("All models finished training successfully")

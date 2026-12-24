from train_hpc import main as train

from pathlib import Path
import json
from datetime import datetime as time
import os
import torch
import torch.distributed as dist

ROUND = 1

with open(
    Path(__file__).resolve().parent
    / f"representation_search/tournaments_configs/{ROUND}.json",
    "r",
) as file:
    tournament_config = json.load(file)

if int(os.environ.get("WORLD_SIZE", 1)) > 1:
    torch.cuda.set_device(int(os.environ.get("LOCAL_RANK", 0)))
    dist.init_process_group("nccl")

# Train all models
had_issues = False
training_start = datetime.now()
try:
    for competitor in tournament_config["competitors"]:
        if not train(competitor["reps"], competitor["name"], verbose=False):
            had_issues = True
            print("Training ended due to time limit")
            break
finally:
    if dist.is_initialized():
        dist.destroy_process_group()

time_taken = time.now() - training_start_time

if not had_issues:
    print("All models finished training successfully")
    print(
        f"Total time taken: {time_taken.days:02d}d, {time_taken.seconds//3600:02d}:{(time_taken.seconds//60)%60:02d}:{time_taken.seconds%60:02d}\n"
    )

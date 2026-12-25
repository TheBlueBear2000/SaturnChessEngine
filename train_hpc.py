"""
Saturn training script, HPC edition, with pluggable input representations.

Features
  * Multi-GPU / multi-node data parallelism (DistributedDataParallel). Also runs
    unchanged as a plain single-process script on one GPU or CPU.
  * Parallel data loading: DataLoader worker processes unpack the bitboards and
    evaluate the extra representations while the GPU trains.
  * Extra representations: channel reps add (8, 8) planes to the 12 default ones,
    value reps add scalars to the 13 default params. Each model is saved under
    models/<name>/ together with a config.json describing its inputs.
  * Resume from a checkpoint (step number is parsed from the file name), or
    `--resume latest` to pick up the newest checkpoint of this model.
  * Saves a checkpoint shortly before the scheduler's time limit (and on
    SIGTERM / SIGINT / SIGUSR1), so no more than a few steps are ever lost.

main(representations_strings, name) returns True if training completed and
False if it stopped early (time limit / signal).

Example SLURM script (one node, 4 GPUs):

    torchrun --standalone --nproc_per_node=4 train_hpc_reps.py --resume latest

Note: BATCH_SIZE is *per GPU*; the effective batch is BATCH_SIZE * world size.
"""


def main(representations_strings=[], name="default", verbose=True):
    import argparse
    import json
    import os
    import re
    import signal
    import subprocess
    import sys
    import time as tm
    from datetime import datetime
    from pathlib import Path

    import numpy as np
    import torch
    import torch.distributed as dist
    import torch.nn as nn
    import torch.nn.functional as F
    import matplotlib

    matplotlib.use("Agg")  # headless nodes have no display
    import matplotlib.pyplot as plt
    from torch.nn.parallel import DistributedDataParallel as DDP
    from torch.utils.data import DataLoader, IterableDataset, get_worker_info

    from network import SaturnNetwork
    import tournament_helpers as tourn_hlps
    from util import mask_to_bitmap
    from saturn_shared import Board

    BASE = Path(__file__).resolve().parent
    SCRIPT_START = tm.monotonic()

    ### CONFIG ###
    DATA_FILE = Path(os.environ.get("SATURN_DATA", BASE / "training_positions.bin"))
    BATCH_SIZE = 256  # PER GPU
    EPOCHS = 1
    SHUFFLE_CHUNK = 100_000  # records shuffled together at a time (~10 MB)
    FEEDBACK_STEPS = 50  # batches between progress prints / loss samples
    CHECKPOINT_FRACTION = 25  # save every 1/25th (4%) of total steps
    STOP_CHECK_STEPS = 10  # how often all ranks agree on "should we stop now?"
    SAFETY_MARGIN = 180  # seconds before the time limit at which we save and quit
    SEED = 1234
    DEFAULT_CHANNELS = 12
    DEFAULT_PARAMS = 13

    # Prepare alternative representations
    all_reps = tourn_hlps.reps_strings_to_functions(representations_strings)
    CHANNELS_SIZE, PARAM_SIZE, channel_reps, value_reps = (
        tourn_hlps.count_channels_and_values_and_filter(all_reps)
    )
    EXTRA_C = CHANNELS_SIZE - DEFAULT_CHANNELS
    EXTRA_V = PARAM_SIZE - DEFAULT_PARAMS
    HAS_REPS = bool(channel_reps or value_reps)

    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--resume",
        default=None,
        help="path to a checkpoint_<step>_weights.pth, or 'latest'",
    )
    parser.add_argument("--epochs", type=int, default=EPOCHS)
    parser.add_argument(
        "--time-limit",
        default=None,
        help="job length in seconds or [D-]HH:MM:SS (default: ask SLURM via squeue)",
    )
    parser.add_argument("--safety-margin", type=int, default=SAFETY_MARGIN)
    parser.add_argument(
        "--workers", type=int, default=None, help="data loader workers per GPU"
    )
    args, _ = parser.parse_known_args()
    EPOCHS = args.epochs

    ### DISTRIBUTED SETUP ###
    RANK = int(os.environ.get("RANK", 0))
    WORLD = int(os.environ.get("WORLD_SIZE", 1))
    LOCAL_RANK = int(os.environ.get("LOCAL_RANK", 0))
    LOCAL_WORLD = int(os.environ.get("LOCAL_WORLD_SIZE", 1))
    DISTRIBUTED = WORLD > 1
    IS_MAIN = RANK == 0

    if torch.cuda.is_available():
        device = torch.device("cuda", LOCAL_RANK)
        torch.cuda.set_device(device)
        torch.backends.cuda.matmul.allow_tf32 = True
        torch.backends.cudnn.allow_tf32 = True
        torch.backends.cudnn.benchmark = True
    else:
        device = torch.device("cpu")
    OWNS_PG = False
    if DISTRIBUTED and not dist.is_initialized():
        dist.init_process_group("nccl" if device.type == "cuda" else "gloo")
        OWNS_PG = True

    USE_AMP = device.type == "cuda" and torch.cuda.is_bf16_supported()

    # CPU budget per rank
    try:
        n_cpu = len(os.sched_getaffinity(0))
    except AttributeError:
        n_cpu = os.cpu_count() or 1
    cpus = int(os.environ.get("SLURM_CPUS_PER_TASK", 0)) or max(1, n_cpu // LOCAL_WORLD)
    if args.workers is not None:
        NUM_WORKERS = args.workers
    elif device.type == "cuda":
        NUM_WORKERS = min(8, max(0, cpus - 1))
    else:
        NUM_WORKERS = min(2, max(0, cpus - 1))
    torch.set_num_threads(2 if device.type == "cuda" else max(1, cpus - NUM_WORKERS))

    def log(*a, skip_verbose=False, **k):
        if IS_MAIN and (verbose or skip_verbose):
            print(*a, **k)

    log(f"Starting model '{name}'...", skip_verbose=True)
    log(
        f"World size {WORLD}, device {device}, {NUM_WORKERS} loader workers/rank, "
        f"bf16 autocast: {USE_AMP}"
    )
    log(
        f"Representations: {representations_strings} -> "
        f"{CHANNELS_SIZE} channels ({EXTRA_C} extra), {PARAM_SIZE} params ({EXTRA_V} extra)"
    )

    # Everything for this model lives in models/<name>/
    MODEL_DIR = BASE / "models" / name
    MODEL_DIR.mkdir(parents=True, exist_ok=True)
    if IS_MAIN:
        with open(MODEL_DIR / "config.json", "w") as f:
            json.dump(
                {
                    "name": name,
                    "representations": list(representations_strings),
                    "channels_size": CHANNELS_SIZE,
                    "param_size": PARAM_SIZE,
                },
                f,
                indent=2,
            )

    CE = nn.CrossEntropyLoss()

    ### STOP HANDLING (signals + wall clock) ###
    STOP_REQUESTED = False

    def _on_signal(signum, frame):
        nonlocal STOP_REQUESTED
        STOP_REQUESTED = True

    for _s in (signal.SIGTERM, signal.SIGINT, signal.SIGUSR1):
        signal.signal(_s, _on_signal)

    def _worker_init(_):
        # Loader workers shouldn't react to the stop signals; the main process does.
        signal.signal(signal.SIGTERM, signal.SIG_DFL)
        signal.signal(signal.SIGINT, signal.SIG_IGN)
        signal.signal(signal.SIGUSR1, signal.SIG_IGN)

    def parse_time(s):
        """'[D-]HH:MM:SS', 'MM:SS' or plain seconds -> seconds (None if unlimited)."""
        s = str(s).strip()
        if not s or s.upper() in ("UNLIMITED", "INVALID", "NOT_SET"):
            return None
        days = 0
        if "-" in s:
            d, s = s.split("-", 1)
            days = int(d)
        parts = [int(p) for p in s.split(":")]
        while len(parts) < 3:
            parts.insert(0, 0)
        h, m, sec = parts
        return days * 86400 + h * 3600 + m * 60 + sec

    def seconds_left():
        if args.time_limit is not None:
            return parse_time(args.time_limit)
        jid = os.environ.get("SLURM_JOB_ID")
        if not jid:
            return None
        try:
            out = subprocess.run(
                ["squeue", "-h", "-j", jid, "-o", "%L"],
                capture_output=True,
                text=True,
                timeout=10,
            ).stdout
            return parse_time(out)
        except Exception:
            return None

    DEADLINE = None
    if IS_MAIN:
        left = seconds_left()
        if left is not None:
            DEADLINE = SCRIPT_START + left - args.safety_margin
            print(
                f"Time limit detected: will save and stop {args.safety_margin}s before the {left}s remaining runs out."
            )
        else:
            print("No time limit detected; relying on signals only.")

    ### RECORD LAYOUT (must match the compile script) ###
    # "<12QI": 12 x uint64 bitboards + uint32 meta = 100 bytes
    RECORD_DTYPE = np.dtype([("bb", "<u8", (12,)), ("meta", "<u4")])
    assert RECORD_DTYPE.itemsize == 100

    # meta bits: 0 turn | 1-4 castling | 5-8 ep file (8 = none) | 9-23 move (6 from, 6 to, 3 promo)
    SHIFTS = np.arange(63, -1, -1, dtype=np.uint64)

    # Compile script promo ints: 0 none, 1 q, 2 r, 3 b, 4 n
    # Model's promotion head order: q, n, b, r
    PROMO_TO_HEAD = np.array([-1, 0, 3, 2, 1], dtype=np.int64)

    def unpack_boards(bb):
        """(B, 12) uint64 -> (B, 12, 8, 8) float32 (bit i -> row i//8, col i%8)."""
        bits = (bb[:, :, None] >> SHIFTS) & np.uint64(1)
        return bits.astype(np.float32).reshape(-1, 12, 8, 8)

    def unpack_params(meta):
        """(B,) uint32 -> (B, 13) float32 (the default params)."""
        meta = meta.astype(np.int64)
        white = meta & 1
        castling = (meta >> 1) & 0xF
        ep = (meta >> 5) & 0xF

        cols = [
            (castling >> 3) & 1,
            (castling >> 2) & 1,
            (castling >> 1) & 1,
            castling & 1,
            white,
        ]
        ep_onehot = (ep[:, None] == np.arange(8)[None, :]).astype(
            np.float32
        )  # 8 = none -> zeros
        return np.concatenate(
            [np.stack(cols, axis=1).astype(np.float32), ep_onehot], axis=1
        )

    ### RECORD -> BOARD -> EXTRA REPRESENTATIONS ###
    # A record's 12 bitboards are the Board's `state` list, in the Board's own order
    # (white P,R,N,B,Q,K then black P,R,N,B,Q,K); the meta word holds the rest.
    # ASSUMPTION to verify: the castling bits of meta, high to low, are
    #   white long, white short, black long, black short
    # i.e. the same order Board stores them and unpack_params feeds them to the model.
    # Board.whiteScore / blackScore are not stored in records and stay 0.
    def record_to_board(bb, meta):
        """One record (12 bitboards + meta) -> Board."""
        meta = int(meta)
        c = (meta >> 1) & 0xF
        ep = (meta >> 5) & 0xF  # 8 = none
        return Board(
            bitboard=[int(x) for x in bb],  # plain Python ints, not numpy uint64
            metadata={
                "castling": (
                    bool((c >> 3) & 1),  # white long
                    bool((c >> 2) & 1),  # white short
                    bool((c >> 1) & 1),  # black long
                    bool(c & 1),  # black short
                ),
                "previousMovePawnPushedFile": ep if ep < 8 else None,
                "whiteMove": bool(meta & 1),
            },
        )

    def eval_reps(board):
        """Evaluate every extra rep on one board.
        Channel reps return a list of 2D (8, 8) int arrays (one plane each);
        value reps return a list of numbers.
        Returns ((EXTRA_C, 8, 8), (EXTRA_V,)) float32. Reps must not modify the board.
        """
        planes = []
        for f in channel_reps:
            for plane in f(board):
                plane = np.asarray(plane, dtype=np.float32)
                if plane.shape != (8, 8):
                    raise ValueError(
                        f"Channel rep {getattr(f, '__name__', f)} returned a plane of "
                        f"shape {plane.shape}; expected (8, 8)."
                    )
                planes.append(plane)
        vals = []
        for f in value_reps:
            vals.extend(
                np.atleast_1d(np.asarray(f(board), dtype=np.float32))
                .reshape(-1)
                .tolist()
            )
        c = np.stack(planes) if planes else np.zeros((0, 8, 8), np.float32)
        v = np.asarray(vals, dtype=np.float32)
        return c, v

    def compute_extras(bb, meta):
        """(n, 12) uint64, (n,) uint32 -> (n, EXTRA_C, 8, 8), (n, EXTRA_V) float32."""
        n = len(meta)
        chans = np.zeros((n, EXTRA_C, 8, 8), dtype=np.float32)
        vals = np.zeros((n, EXTRA_V), dtype=np.float32)
        if not HAS_REPS:
            return chans, vals
        for i in range(n):
            c, v = eval_reps(record_to_board(bb[i], meta[i]))
            chans[i] = c
            vals[i] = v
        return chans, vals

    ### LOAD MOVES ###
    with open(BASE / "allowed_moves.json", "r") as file:
        allowed_moves = json.load(file)

    # Lookup table: (from | to << 6) -> index in allowed_moves, or -1
    move_lookup = np.full(4096, -1, dtype=np.int64)
    for idx, mv in enumerate(allowed_moves):
        mv = mv.lower()
        f = (ord(mv[0]) - 97) + (int(mv[1]) - 1) * 8
        t = (ord(mv[2]) - 97) + (int(mv[3]) - 1) * 8
        move_lookup[f | (t << 6)] = idx

    ### LOAD DATA ###
    records = np.memmap(
        DATA_FILE, dtype=RECORD_DTYPE, mode="r"
    )  # ignores trailing partial record
    N = len(records)

    # Chunk layout. Every rank sees the same chunk, in the same shuffled order, and
    # takes every WORLD-th batch of it, so all ranks always run the same number of
    # steps (required by DDP) and the data order is reproducible for resuming.
    CHUNK_STARTS = np.arange(0, N, SHUFFLE_CHUNK)
    CHUNK_LEN = np.minimum(SHUFFLE_CHUNK, N - CHUNK_STARTS)
    CHUNK_NB = (CHUNK_LEN // BATCH_SIZE) // WORLD  # batches per rank per chunk
    STEPS_PER_EPOCH = int(CHUNK_NB.sum())
    TOTAL_STEPS = STEPS_PER_EPOCH * EPOCHS
    log(
        f"{N} records, {STEPS_PER_EPOCH} steps per epoch (per rank), {TOTAL_STEPS} total"
    )

    # Check that the reps produce exactly the channel / param counts that were
    # declared. Runs on every rank so a failure stops all of them together.
    if HAS_REPS and N > 0:
        c, v = eval_reps(record_to_board(records[0]["bb"], records[0]["meta"]))
        if c.shape[0] != EXTRA_C or v.shape[0] != EXTRA_V:
            raise ValueError(
                f"Representations produce {c.shape[0]} extra channels and {v.shape[0]} "
                f"extra params, but CHANNELS_SIZE/PARAM_SIZE imply {EXTRA_C} and {EXTRA_V}."
            )

    # Sanity check: vectorised unpacking must agree with mask_to_bitmap
    if IS_MAIN:
        try:
            ref = np.array(
                [np.array(mask_to_bitmap(int(c))) for c in records[0]["bb"]],
                dtype=np.float32,
            ).reshape(12, 8, 8)
            if verbose and not np.array_equal(
                ref, unpack_boards(np.array(records[:1]["bb"]))[0]
            ):
                print("WARNING: unpack_boards disagrees with mask_to_bitmap!")
        except Exception as e:
            print(f"Could not verify bitmap ordering against mask_to_bitmap: {e}")

    def prepare(batch):
        """Raw records -> tensors. Runs inside the loader workers."""
        meta = batch["meta"].astype(np.int64)
        move_key = (meta >> 9) & 0xFFF  # from | to << 6
        promo_int = (meta >> 21) & 0x7
        targets = move_lookup[move_key]
        valid = (targets >= 0) & (
            promo_int <= 4
        )  # promo > 4 can't come from the compile script
        skipped = int((~valid).sum())
        if not valid.any():
            return (
                torch.zeros(0, CHANNELS_SIZE, 8, 8),
                torch.zeros(0, PARAM_SIZE),
                torch.zeros(0, dtype=torch.long),
                torch.zeros(0, dtype=torch.long),
                torch.tensor(skipped),
            )
        bb_v = batch["bb"][valid]
        meta_v = batch["meta"][valid]
        board = unpack_boards(bb_v)
        params = unpack_params(meta_v)
        if HAS_REPS:
            extra_c, extra_v = compute_extras(bb_v, meta_v)
            board = np.concatenate([board, extra_c], axis=1)
            params = np.concatenate([params, extra_v], axis=1)
        return (
            torch.from_numpy(board),
            torch.from_numpy(params),
            torch.from_numpy(targets[valid]),
            torch.from_numpy(PROMO_TO_HEAD[promo_int[valid]]),
            torch.tensor(skipped),
        )

    class BatchStream(IterableDataset):
        """Yields this rank's batches for one epoch, starting at local step `first_step`.
        Worker w of W handles local steps first_step + w, + W, ...; the DataLoader
        returns them round-robin, so the global order is preserved."""

        def __init__(self, epoch, first_step):
            self.epoch = epoch
            self.first_step = first_step
            self.order = np.random.default_rng([SEED, epoch]).permutation(
                len(CHUNK_STARTS)
            )
            self.cum = np.cumsum(CHUNK_NB[self.order])

        def _load_chunk(self, c):
            ci = int(self.order[c])
            start = int(CHUNK_STARTS[ci])
            chunk = np.array(records[start : start + int(CHUNK_LEN[ci])])  # into RAM
            perm = np.random.default_rng([SEED, self.epoch, ci]).permutation(len(chunk))
            return chunk[perm]

        def __iter__(self):
            info = get_worker_info()
            wid, nw = (info.id, info.num_workers) if info else (0, 1)
            cached_c, chunk = -1, None
            for j in range(self.first_step + wid, STEPS_PER_EPOCH, nw):
                c = int(np.searchsorted(self.cum, j, side="right"))
                k = j - (int(self.cum[c - 1]) if c else 0)
                if c != cached_c:
                    chunk, cached_c = self._load_chunk(c), c
                off = (k * WORLD + RANK) * BATCH_SIZE
                yield prepare(chunk[off : off + BATCH_SIZE])

    ### CHECKPOINT HELPERS ###
    CKPT_RE = re.compile(r"checkpoint_(\d+)_weights\.pth$")

    def find_latest():
        best = None
        for p in MODEL_DIR.glob("checkpoint_*_weights.pth"):
            m = CKPT_RE.search(p.name)
            if m and (best is None or int(m.group(1)) > best[0]):
                best = (int(m.group(1)), p)
        return best[1] if best else None

    def atomic_save(obj, path):
        """Write to a temp file then rename, so a kill mid-write can't corrupt a checkpoint."""
        tmp = path.with_name(path.name + ".tmp")
        torch.save(obj, tmp)
        os.replace(tmp, path)

    ### BUILD MODEL ###
    torch.manual_seed(SEED)
    model = SaturnNetwork(
        input_channels=CHANNELS_SIZE,
        n_params=PARAM_SIZE,
        channel_reps=[f.__name__ for f in channel_reps],
        value_reps=[f.__name__ for f in value_reps],
    )

    start_step = 0
    losses = []  # list of (step, avg_loss)
    opt_state = None

    if args.resume:
        ckpt = find_latest() if args.resume == "latest" else Path(args.resume)
        if ckpt is None:
            log("No checkpoint found for --resume latest; starting from scratch.")
        else:
            m = CKPT_RE.search(ckpt.name)
            if m:
                start_step = int(m.group(1))
            else:
                log(
                    f"WARNING: no step number in '{ckpt.name}'; weights loaded, step counter starts at 0."
                )
            log(f"Resuming from {ckpt} (step {start_step})")
            model.load_state_dict(torch.load(ckpt, map_location="cpu"))
            state_path = ckpt.with_name(ckpt.name.replace("_weights.pth", "_state.pt"))
            if state_path.exists():
                state = torch.load(state_path, map_location="cpu")
                opt_state = state["optimizer"]
                losses = list(state.get("losses", []))
                if (
                    state.get("world_size") != WORLD
                    or state.get("batch_size") != BATCH_SIZE
                ):
                    log(
                        "WARNING: world size / batch size differ from the checkpointed run, "
                        "so the data position implied by the step number is only approximate."
                    )
            else:
                log(
                    "No optimizer state file next to the weights; optimizer starts fresh."
                )

    model.to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=0.0001, weight_decay=0.01)
    if opt_state is not None:
        optimizer.load_state_dict(opt_state)

    net = (
        DDP(model, device_ids=[LOCAL_RANK] if device.type == "cuda" else None)
        if DISTRIBUTED
        else model
    )

    if start_step >= TOTAL_STEPS:
        log(
            f"Step {start_step} >= total steps {TOTAL_STEPS}: training already finished."
        )
        if DISTRIBUTED and OWNS_PG:
            dist.destroy_process_group()
        return True

    def save_plot():
        plt.clf()
        if losses:
            plt.plot([s for s, _ in losses], [l for _, l in losses])
        plt.xlabel("step")
        plt.ylabel("loss")
        plt.title(name)
        plt.savefig(MODEL_DIR / "losses_plot.png")

    def save_checkpoint(step):
        """Rank 0 writes; everyone waits. State file goes first so a weights file
        existing implies its optimizer state does too."""
        if IS_MAIN:
            w = MODEL_DIR / f"checkpoint_{step}_weights.pth"
            atomic_save(
                {
                    "optimizer": optimizer.state_dict(),
                    "step": step,
                    "losses": losses,
                    "world_size": WORLD,
                    "batch_size": BATCH_SIZE,
                },
                w.with_name(f"checkpoint_{step}_state.pt"),
            )
            atomic_save(model.state_dict(), w)
            (MODEL_DIR / "latest_checkpoint.txt").write_text(str(w))
            save_plot()
            if verbose:
                print(f"Saved model at step {step}{50 * ' '}")
        if DISTRIBUTED:
            dist.barrier()

    def fmt(seconds):
        seconds = int(seconds)
        return f"{seconds // 86400:02d}d, {(seconds % 86400) // 3600:02d}:{(seconds // 60) % 60:02d}:{seconds % 60:02d}"

    ### TRAIN ###
    log("Beginning training...")
    CKPT_EVERY = max(1, TOTAL_STEPS // CHECKPOINT_FRACTION)
    EOL = "\r" if sys.stdout.isatty() else "\n"
    training_start = datetime.now()

    step = start_step
    last_saved = start_step if start_step else -1
    records_skipped = 0
    running_loss = torch.zeros((), device=device)
    running_steps = 0
    stopped_early = False
    loss = torch.zeros((), device=device)

    start_epoch, start_offset = divmod(start_step, STEPS_PER_EPOCH)
    net.train()

    for epoch in range(start_epoch, EPOCHS):
        first = start_offset if epoch == start_epoch else 0
        loader = DataLoader(
            BatchStream(epoch, first),
            batch_size=None,
            num_workers=NUM_WORKERS,
            prefetch_factor=4 if NUM_WORKERS else None,
            pin_memory=device.type == "cuda",
            worker_init_fn=_worker_init,
        )
        for board, params, move_target, promo_target, skipped in loader:
            records_skipped += int(skipped)
            empty = board.shape[0] == 0
            if empty:
                # Every record in this batch was invalid. All ranks must still run
                # forward/backward or DDP deadlocks, so use a dummy batch with zero loss.
                board = torch.zeros(2, CHANNELS_SIZE, 8, 8)
                params = torch.zeros(2, PARAM_SIZE)
                move_target = torch.zeros(2, dtype=torch.long)
                promo_target = torch.full((2,), -1, dtype=torch.long)
            board = board.to(device, non_blocking=True)
            params = params.to(device, non_blocking=True)
            move_target = move_target.to(device, non_blocking=True)
            promo_target = promo_target.to(device, non_blocking=True)

            optimizer.zero_grad(set_to_none=True)
            with torch.autocast(
                device_type=device.type, dtype=torch.bfloat16, enabled=USE_AMP
            ):
                move_logits, promotion_logits = net(board, params)
            move_logits = move_logits.float()
            promotion_logits = promotion_logits.float()

            loss_move = CE(move_logits, move_target)
            # ignore_index avoids a GPU sync; the "+ 0*sum" keeps the promotion head
            # in the graph even when no sample has a promotion (DDP needs that).
            loss_promotion = (
                F.cross_entropy(
                    promotion_logits, promo_target, ignore_index=-1, reduction="sum"
                )
                / len(promo_target)
                + promotion_logits.sum() * 0.0
            )
            loss = loss_move + 0.2 * loss_promotion
            if empty:
                loss = loss * 0.0
            loss.backward()
            torch.nn.utils.clip_grad_norm_(net.parameters(), max_norm=1.0)
            optimizer.step()

            step += 1
            running_loss += loss.detach()
            running_steps += 1

            if step % FEEDBACK_STEPS == 0:
                avg = running_loss / running_steps
                if DISTRIBUTED:
                    dist.all_reduce(avg)
                    avg /= WORLD
                avg = avg.item()
                done = step - start_step
                eta = (
                    (datetime.now() - training_start).total_seconds()
                    / done
                    * (TOTAL_STEPS - step)
                )
                progress = (
                    f"[{name}] Epoch {epoch + 1}/{EPOCHS}, batch {step}/{TOTAL_STEPS}, "
                    f"ETA: {fmt(eta)}, Current loss: {avg:.4f}{20 * ' '}"
                )
                if IS_MAIN:
                    if verbose:
                        print(progress, end=EOL, flush=True)
                    with open(MODEL_DIR / "progress.txt", "w") as f:
                        f.write(progress)
                    losses.append((step, avg))
                running_loss.zero_()
                running_steps = 0

            # Regular checkpoint every 4%
            if step % CKPT_EVERY == 0:
                save_checkpoint(step)
                last_saved = step

            # All ranks agree whether to stop (signal on any rank, or deadline on rank 0)
            if step % STOP_CHECK_STEPS == 0:
                flag = STOP_REQUESTED or (
                    IS_MAIN and DEADLINE is not None and tm.monotonic() >= DEADLINE
                )
                t = torch.tensor([1.0 if flag else 0.0], device=device)
                if DISTRIBUTED:
                    dist.all_reduce(t, op=dist.ReduceOp.MAX)
                if t.item() > 0:
                    stopped_early = True
                    break
        del loader
        if stopped_early:
            break

    if stopped_early:
        log(
            f"\nStop requested (time limit / signal) at step {step}. Saving...",
            skip_verbose=True,
        )
        if step != last_saved:
            save_checkpoint(step)
        log(
            f"Resume with: --resume {MODEL_DIR / f'checkpoint_{step}_weights.pth'}  (or --resume latest)"
        )
    else:
        sk = torch.tensor([records_skipped], device=device)
        if DISTRIBUTED:
            dist.all_reduce(sk)
        log()
        log(
            f"Training complete! Final loss: {loss.item():.4f}. {int(sk.item())} records skipped (move not in allowed list).\n"
            f"Total time taken: {fmt((datetime.now() - training_start).total_seconds())}\n"
            f"Saving...",
            skip_verbose=True,
        )
        if step != last_saved:
            save_checkpoint(step)  # lets `--resume latest` recognise a finished run
        if IS_MAIN:
            atomic_save(model.state_dict(), MODEL_DIR / f"{name}_final.pth")
            save_plot()
            if verbose:
                print("Saved and done!")

    if DISTRIBUTED and OWNS_PG:
        dist.barrier()
        dist.destroy_process_group()
    return not stopped_early


if __name__ == "__main__":
    main()

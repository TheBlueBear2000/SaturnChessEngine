import math
import torch
import torch.nn as nn
from pathlib import Path
import json
from tournament_helpers import build_flip_tables

# Constants for board rotation
TURN_IDX = 4  # params[:, 4] = white to move
CASTLE_SWAP = [2, 3, 0, 1]  # params[:, 0:4]: swap the white pair with the black pair
COLOR_SWAP = list(range(6, 12)) + list(
    range(6)
)  # channels 0-5 = white pieces, 6-11 = black
BOARD_IS_ROTATED = True  # token t holds square 63 - t (bit i == square i, a1 = 0)


def build_move_tables(allowed_moves, board_is_rotated=BOARD_IS_ROTATED):
    """For every allowed move, the index into the flattened 64x64 (from-token, to-token)
    logit grid, for white-to-move and for black-to-move (mirrored) positions."""

    def sq(s):  # "e2" -> 12, a1 = 0
        return (ord(s[0]) - 97) + (int(s[1]) - 1) * 8

    frm = torch.tensor([sq(m.lower()[0:2]) for m in allowed_moves])
    to = torch.tensor([sq(m.lower()[2:4]) for m in allowed_moves])
    tok = (lambda s: 63 - s) if board_is_rotated else (lambda s: s)

    white_idx = tok(frm) * 64 + tok(to)
    # Flipping the rank axis of the (8,8) grid maps token t -> t ^ 56
    black_idx = (tok(frm) ^ 56) * 64 + (tok(to) ^ 56)
    return white_idx, black_idx


def normalise_inputs(image, params, ch_src, ch_sign, p_src, p_sign):
    """Return inputs in the side-to-move-is-white frame, plus the white-to-move mask."""
    white = params[:, TURN_IDX] > 0.5

    flipped = image[:, ch_src] * ch_sign.view(1, -1, 1, 1).to(image.dtype)
    flipped = flipped.flip(dims=[2])
    image = torch.where(white.view(-1, 1, 1, 1), image, flipped)

    p_black = params[:, p_src] * p_sign.to(params.dtype)
    p_black[:, TURN_IDX] = 1.0
    params = torch.where(white.view(-1, 1), params, p_black)
    return image, params, white


def split_encoder_budget(
    target_encoder_params, input_channels, n_params, board_cells=64, param_fraction=None
):
    """Split the encoder budget between the 2D (board) and 1D (parameter) branches."""
    if param_fraction is None:
        # Proportional to raw input size: C*64 board values vs n_params scalars
        param_fraction = n_params / (input_channels * board_cells + n_params)
    param_budget = target_encoder_params * param_fraction
    return target_encoder_params - param_budget, param_budget


def calculate_encoder_width(target_params, input_channels, d_model=128, multiple=8):
    candidates = range(multiple, 1025, multiple)

    def parameter_count(c):
        return 9 * input_channels * c + 54 * c**2 + c * d_model + d_model + 14 * c

    return min(candidates, key=lambda c: abs(parameter_count(c) - target_params))


def calculate_param_encoder_width(target_params, n_params, d_model=128, multiple=8):
    # Linear(n_params, h) -> ReLU -> Linear(h, d_model)
    candidates = range(multiple, 1025, multiple)

    def parameter_count(h):
        return n_params * h + h + h * d_model + d_model

    return min(candidates, key=lambda h: abs(parameter_count(h) - target_params))


def normalise_image(image, params):
    # image: (B, C, 8, 8), params: (B, n_params); params[:, 4] is whiteMove.
    # Mirror (flip ranks) only the samples where the model plays black.
    white_move = params[:, 4].bool().view(-1, 1, 1, 1)
    return torch.where(white_move, image, image.flip(dims=[2]))


class AttentionPolicyHead(nn.Module):
    """logit[from, to] = q(from-square token) . k(to-square token), then pick the legal-move-list entries."""

    def __init__(self, d_model, d_qk, white_idx, black_idx):
        super().__init__()
        self.q = nn.Linear(d_model, d_qk)
        self.k = nn.Linear(d_model, d_qk)
        self.scale = 1.0 / math.sqrt(d_qk)
        self.register_buffer("white_idx", white_idx, persistent=False)
        self.register_buffer("black_idx", black_idx, persistent=False)

    def forward(self, squares, white):
        # squares: (B, 64, d_model), in the normalised frame
        grid = (
            torch.einsum("bfd,btd->bft", self.q(squares), self.k(squares)) * self.scale
        )
        grid = grid.flatten(1)  # (B, 4096)
        idx = torch.where(white[:, None], self.white_idx[None], self.black_idx[None])
        return grid.gather(1, idx)  # (B, n_moves), absolute move order


class ResidualBlock(nn.Module):
    def __init__(self, channels):
        super().__init__()
        self.conv1 = nn.Conv2d(channels, channels, kernel_size=3, padding=1, bias=False)
        self.bn1 = nn.BatchNorm2d(channels)
        self.conv2 = nn.Conv2d(channels, channels, kernel_size=3, padding=1, bias=False)
        self.bn2 = nn.BatchNorm2d(channels)
        self.relu = nn.ReLU(inplace=True)

    def forward(self, x):
        residual = x
        x = self.relu(self.bn1(self.conv1(x)))
        x = self.bn2(self.conv2(x))
        return self.relu(x + residual)


class SaturnNetwork(nn.Module):
    def __init__(
        self,
        channel_reps=(),
        value_reps=(),
        target_params=5_100_000,
        target_encoder_params=565_000,
        input_channels=12,
        n_params=13,
        d_model=256,
        n_heads=8,
        d_qk=64,
        dropout=0.0,
        n_layers=None,  # None = derive from target_params; an int overrides it
        param_fraction=None,
    ):
        super().__init__()

        ch_src, ch_sign, p_src, p_sign = build_flip_tables(channel_reps, value_reps)

        assert len(ch_src) == input_channels and len(p_src) == n_params, (
            f"flip tables give {len(ch_src)}/{len(p_src)} but network expects "
            f"{input_channels}/{n_params}"
        )

        # persistent=False keeps state_dict keys unchanged, so old checkpoints still load
        self.register_buffer("ch_src", ch_src, persistent=False)
        self.register_buffer("ch_sign", ch_sign, persistent=False)
        self.register_buffer("p_src", p_src, persistent=False)
        self.register_buffer("p_sign", p_sign, persistent=False)

        cnn_budget, param_budget = split_encoder_budget(
            target_encoder_params,
            input_channels,
            n_params,
            param_fraction=param_fraction,
        )
        encoder_width = calculate_encoder_width(
            cnn_budget, input_channels, d_model, multiple=8
        )
        param_hidden = calculate_param_encoder_width(
            param_budget, n_params, d_model, multiple=8
        )
        self.encoder_width, self.param_hidden = encoder_width, param_hidden

        self.cnn = nn.Sequential(
            nn.Conv2d(input_channels, encoder_width, 3, padding=1, bias=False),
            nn.BatchNorm2d(encoder_width),
            nn.ReLU(inplace=True),
            ResidualBlock(encoder_width),
            ResidualBlock(encoder_width),
            ResidualBlock(encoder_width),
        )
        self.board_projection = nn.Sequential(
            nn.Conv2d(encoder_width, d_model, kernel_size=1), nn.ReLU(inplace=True)
        )
        self.param_fc = nn.Sequential(
            nn.Linear(n_params, param_hidden),
            nn.ReLU(inplace=True),
            nn.Linear(param_hidden, d_model),
        )

        # ---- transformer depth ----
        fixed_backbone_params = 64 * d_model + d_model + 2 * d_model
        head_params = 2 * (d_model * d_qk + d_qk) + 4 * d_model + 4
        encoder_params = sum(
            p.numel()
            for m in (self.cnn, self.board_projection, self.param_fc)
            for p in m.parameters()
        )
        dim_feedforward = d_model * 4
        layer_params = (
            4 * d_model**2
            + 2 * d_model * dim_feedforward
            + 9 * d_model
            + dim_feedforward
        )

        if n_layers is None:
            remaining = (
                target_params - encoder_params - fixed_backbone_params - head_params
            )
            if remaining <= 0:
                raise ValueError("Parameter budget is too small.")
            n_layers = max(1, remaining // layer_params)
        self.n_layers = int(n_layers)

        self.position_embedding = nn.Parameter(torch.randn(1, 64, d_model) * 0.02)
        self.cls_token = nn.Parameter(torch.randn(1, 1, d_model) * 0.02)
        self.transformer_layers = nn.ModuleList(
            [
                nn.TransformerEncoderLayer(
                    d_model=d_model,
                    nhead=n_heads,
                    dim_feedforward=dim_feedforward,
                    dropout=dropout,
                    activation="gelu",
                    batch_first=True,
                    norm_first=True,
                )
                for _ in range(self.n_layers)
            ]
        )
        self.transformer_norm = nn.LayerNorm(d_model)

        with open(Path(__file__).resolve().parent / "allowed_moves.json", "r") as file:
            allowed_moves = json.load(file)
        white_idx, black_idx = build_move_tables(allowed_moves)
        self.policy_head = AttentionPolicyHead(d_model, d_qk, white_idx, black_idx)
        self.category_head = nn.Linear(d_model, 4)

        self.encoder_params = encoder_params
        self.total_params = sum(p.numel() for p in self.parameters() if p.requires_grad)

    def forward(self, raw_image, params):
        image, params, white = normalise_inputs(
            raw_image, params, self.ch_src, self.ch_sign, self.p_src, self.p_sign
        )
        B = image.shape[0]

        x = self.board_projection(self.cnn(image))
        x = x.flatten(2).transpose(1, 2) + self.position_embedding

        p = self.param_fc(params)
        cls = self.cls_token.expand(B, -1, -1) + p.unsqueeze(1)
        x = torch.cat([cls, x], dim=1)

        for layer in self.transformer_layers:
            x = layer(x)
        x = self.transformer_norm(x)

        move_logits = self.policy_head(
            x[:, 1:], white
        )  # already in absolute move order
        category_logits = self.category_head(
            x[:, 0]
        )  # promotion piece: colour-independent
        return move_logits, category_logits

import math
import torch
import torch.nn as nn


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
    # image: (B, C, 8, 8), params: (B, n_params); params[:, 5] is whiteMove.
    # Mirror (flip ranks) only the samples where the model plays black.
    white_move = params[:, 5].bool().view(-1, 1, 1, 1)
    return torch.where(white_move, image, image.flip(dims=[2]))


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
        n_outputs=1792,
        target_params=5_100_000,
        target_encoder_params=565_000,
        input_channels=12,
        n_params=13,
        d_model=128,
        n_heads=4,
        dropout=0.1,
        param_fraction=None,  # share of encoder budget for the 1D branch (None = by input size)
    ):
        super().__init__()

        # ENCODER BUDGET SPLIT (2D board branch + 1D parameter branch)
        cnn_budget, param_budget = split_encoder_budget(
            target_encoder_params,
            input_channels,
            n_params,
            param_fraction=param_fraction,
        )
        # The CNN's projection already includes d_model; param MLP's final layer is
        # sized inside its own formula, so each branch is solved independently.

        encoder_width = calculate_encoder_width(
            cnn_budget, input_channels, d_model, multiple=8
        )
        param_hidden = calculate_param_encoder_width(
            param_budget, n_params, d_model, multiple=8
        )
        self.encoder_width = encoder_width
        self.param_hidden = param_hidden

        # 2D branch
        self.cnn = nn.Sequential(
            nn.Conv2d(
                input_channels, encoder_width, kernel_size=3, padding=1, bias=False
            ),
            nn.BatchNorm2d(encoder_width),
            nn.ReLU(inplace=True),
            ResidualBlock(encoder_width),
            ResidualBlock(encoder_width),
            ResidualBlock(encoder_width),
        )
        self.board_projection = nn.Sequential(
            nn.Conv2d(encoder_width, d_model, kernel_size=1), nn.ReLU(inplace=True)
        )

        # 1D branch (now scalable)
        self.param_fc = nn.Sequential(
            nn.Linear(n_params, param_hidden),
            nn.ReLU(inplace=True),
            nn.Linear(param_hidden, d_model),
        )

        # REMAINING PARAMETER BUDGET
        fixed_backbone_params = (
            64 * d_model  # Positional embeddings
            + d_model  # CLS token
            + 2 * d_model  # Transformer norm
        )  # (parameter embedding is now part of encoder_params)

        head_params = n_outputs * d_model + 4 * d_model + 4

        encoder_params = (
            sum(p.numel() for p in self.cnn.parameters())
            + sum(p.numel() for p in self.board_projection.parameters())
            + sum(p.numel() for p in self.param_fc.parameters())
        )

        remaining_params = (
            target_params - encoder_params - fixed_backbone_params - head_params
        )
        if remaining_params <= 0:
            raise ValueError("Parameter budget is too small.")

        # TRANSFORMER
        dim_feedforward = d_model * 4
        layer_params = (
            4 * d_model**2
            + 2 * d_model * dim_feedforward
            + 9 * d_model
            + dim_feedforward
        )
        self.n_layers = int(max(1, remaining_params // layer_params))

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

        # OUTPUT HEADS
        self.move_embedding = nn.Embedding(n_outputs, d_model)
        self.category_head = nn.Linear(d_model, 4)

        # REPORTING
        self.encoder_params = encoder_params
        self.total_params = sum(p.numel() for p in self.parameters() if p.requires_grad)

    def forward(self, raw_image, params):
        image = normalise_image(raw_image, params)
        batch_size = image.shape[0]

        x = self.cnn(image)
        x = self.board_projection(x)
        x = x.flatten(2).transpose(1, 2)
        x = x + self.position_embedding

        p = self.param_fc(params)
        cls = self.cls_token.expand(batch_size, -1, -1) + p.unsqueeze(1)
        x = torch.cat([cls, x], dim=1)

        for layer in self.transformer_layers:
            x = layer(x)
        x = self.transformer_norm(x)

        position = x[:, 0, :]
        move_embeddings = self.move_embedding.weight
        move_logits = (position @ move_embeddings.T) / math.sqrt(
            move_embeddings.shape[-1]
        )
        category_logits = self.category_head(position)

        return move_logits, category_logits

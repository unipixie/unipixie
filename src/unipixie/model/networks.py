"""Voxel encoder, grid and vector decoders, and the shared LBS projection."""

from typing import Optional

import torch
from torch import nn
from torch.nn import functional as F

from .layers import FourierPositionalEncoding3D, LayerNorm32, PhysicsDiTBlock, TimeEncoder, TokenizerBlock
from .runtime import create_coordinates_grid


class GridEncoder(nn.Module):
    """Encode a 3D feature grid into latent query tokens."""

    def __init__(self, in_channels: int = 768, model_channels: int = 192,
                 out_dim: int = 512, num_tokens: int = 64, num_blocks: int = 6,
                 n_heads: int = 8, num_pos_freqs: int = 16) -> None:
        super().__init__()
        self.out_dim = out_dim

        self.conv_stem = nn.Sequential(
            nn.Conv3d(in_channels, model_channels, 4, stride=2, padding=1),
            nn.ReLU(),
            nn.Conv3d(model_channels, out_dim, 4, stride=2, padding=1),
            nn.ReLU(),
        )

        self.token_embed = nn.Parameter(torch.randn(1, num_tokens, out_dim))

        self.pos_encoder = FourierPositionalEncoding3D(num_frequencies=num_pos_freqs)
        self.pos_proj = nn.Linear(self.pos_encoder.output_dim, out_dim)
        grid = create_coordinates_grid(16, 16, 16, self.token_embed.device)
        self.register_buffer("coords_16", grid.view(16, 16, 16, 3))

        self.blocks = nn.ModuleList([TokenizerBlock(out_dim, n_heads) for _ in range(num_blocks)])
        self.output_norm = LayerNorm32(out_dim)

    def forward(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        grid_features = self.conv_stem(x)
        batch_size = grid_features.shape[0]
        context = grid_features.flatten(2).transpose(1, 2)

        positions = self.pos_encoder(self.coords_16.view(-1, 3))
        context = context + self.pos_proj(positions).unsqueeze(0)

        tokens = self.token_embed.expand(batch_size, -1, -1)
        for block in self.blocks:
            tokens = block(tokens, context)

        return self.output_norm(tokens), grid_features


class _ConditionedDecoder(nn.Module):
    """Combine time, optional style and the pooled visual tokens for each DiT block."""

    def _init_condition(self, style, latent_dim, feature_dim):
        self.style_enabled = bool(style and style.get("enable", False))
        self.clamp_output = float(style.get("clamp_output", 0.0)) if style else 0.0
        if self.style_enabled:
            self.style_dim = int(style.get("style_dim", 64))
            self.style_adapter = nn.Sequential(
                nn.Linear(self.style_dim, latent_dim),
                nn.SiLU(),
                nn.Linear(latent_dim, latent_dim),
            )
        input_dim = latent_dim * (3 if self.style_enabled else 2)
        self.cond_fuser = nn.Sequential(
            nn.Linear(input_dim, feature_dim * 4),
            nn.SiLU(),
            nn.Linear(feature_dim * 4, latent_dim),
        )

    def _init_blocks(self, feature_dim, latent_dim, n_heads, num_blocks, use_qk_norm):
        self.blocks = nn.ModuleList(
            PhysicsDiTBlock(feature_dim, latent_dim, n_heads, use_qk_norm=use_qk_norm)
            for _ in range(num_blocks)
        )
        self.final_norm = LayerNorm32(feature_dim)

    def _build_condition(self, time, tokens, style_z, style_drop_mask):
        time_embedding = self.time_encoder(time)
        inputs = [time_embedding]
        if self.style_enabled:
            if style_z is None:
                style = torch.zeros_like(time_embedding)
            else:
                style = self.style_adapter(style_z)
                if style_drop_mask is not None:
                    style = style * (~style_drop_mask.bool().view(-1, 1)).float()
            inputs.append(style)
        inputs.append(tokens.mean(dim=1))
        return self.cond_fuser(torch.cat(inputs, dim=1))


class PhysicsDiTDecoder(_ConditionedDecoder):
    """Decode a physical field at the requested 3D positions."""

    def __init__(
        self,
        head_out_channels: dict,
        shared_in_channels: int,
        latent_dim: int,
        feature_dim: int,
        num_blocks: int,
        n_heads: int,
        num_pos_freqs: int = 16,
        use_skip_connection: bool = False,
        encoder_feature_dim: int = 512,
        style: Optional[dict] = None,
        use_qk_norm: bool = False,
        time_encoder_cfg: Optional[dict] = None,
    ):
        super().__init__()
        self.head_out_channels = dict(head_out_channels)
        self.shared_in_channels = int(shared_in_channels)
        self.property_proj = nn.Linear(self.shared_in_channels, feature_dim)
        self.pos_encoder = FourierPositionalEncoding3D(num_frequencies=num_pos_freqs)
        self.coord_proj = nn.Linear(self.pos_encoder.output_dim, feature_dim)
        time_encoder_cfg = time_encoder_cfg or {}
        self.time_encoder = TimeEncoder(
            latent_dim, use_stable_freqs=time_encoder_cfg.get("use_stable_freqs", False)
        )

        self._init_condition(style, latent_dim, feature_dim)
        self.use_skip_connection = use_skip_connection
        if self.use_skip_connection:
            self.skip_feature_proj = nn.Linear(encoder_feature_dim, feature_dim)

        self._init_blocks(feature_dim, latent_dim, n_heads, num_blocks, use_qk_norm)
        self.head_final_projs = nn.ModuleDict()
        for name, channels in self.head_out_channels.items():
            projection = nn.Linear(feature_dim, int(channels))
            nn.init.zeros_(projection.weight)
            nn.init.zeros_(projection.bias)
            self.head_final_projs[name] = projection

    def forward(
        self,
        head: str,
        x_t: torch.Tensor,
        coords: torch.Tensor,
        t: torch.Tensor,
        latent_emb: torch.Tensor,
        encoder_features: Optional[torch.Tensor] = None,
        style_z: Optional[torch.Tensor] = None,
        style_drop_mask: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        # Both grid heads use the checkpoint's shared input projection.
        padding = self.shared_in_channels - x_t.shape[-1]
        if padding > 0:
            x_t = F.pad(x_t, (0, padding))
        h = self.property_proj(x_t) + self.coord_proj(self.pos_encoder(coords))
        if self.use_skip_connection and encoder_features is not None:
            # Query coordinates are z, y, x. grid_sample expects x, y, z.
            grid = coords.flip(-1)[:, None, None]
            sampled = F.grid_sample(
                encoder_features, grid, mode="bilinear", padding_mode="border", align_corners=False,
            )
            h = h + self.skip_feature_proj(sampled[:, :, 0, 0].transpose(1, 2))

        # The released DiT uses one modulation vector per object, from the first query time.
        cond_emb = self._build_condition(t[:, 0], latent_emb, style_z, style_drop_mask)
        for block in self.blocks:
            h = block(h, latent_emb, cond_emb)
        h = self.final_norm(h)
        out = self.head_final_projs[head](h)
        if self.clamp_output > 0:
            out = torch.clamp(out, -self.clamp_output, self.clamp_output)

        return out


class SpringDecoder(_ConditionedDecoder):
    """DiT-style flow matching decoder for vector-valued targets."""

    def __init__(
        self,
        vector_channels: int,
        latent_dim: int = 512,
        feature_dim: int = 512,
        num_blocks: int = 4,
        n_heads: int = 8,
        use_qk_norm: bool = False,
        style: Optional[dict[str, object]] = None,
    ) -> None:
        super().__init__()

        if num_blocks < 1:
            raise ValueError("num_blocks must be >= 1")

        self.vector_channels = int(vector_channels)
        self.time_encoder = TimeEncoder(latent_dim)
        self._init_condition(style, latent_dim, feature_dim)
        self.vector_proj = nn.Linear(vector_channels, feature_dim)
        self._init_blocks(feature_dim, latent_dim, n_heads, num_blocks, use_qk_norm)
        self.final_proj = nn.Linear(feature_dim, vector_channels)

        nn.init.zeros_(self.final_proj.weight)
        nn.init.zeros_(self.final_proj.bias)

    def forward(
        self,
        x_t: torch.Tensor,
        t: torch.Tensor,
        latent_emb: torch.Tensor,
        style_z: Optional[torch.Tensor] = None,
        style_drop_mask: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        cond_emb = self._build_condition(t, latent_emb, style_z, style_drop_mask)

        h = self.vector_proj(x_t).unsqueeze(1)
        for block in self.blocks:
            h = block(h, latent_emb, cond_emb)
        h = self.final_norm(h)
        out = self.final_proj(h.squeeze(1))
        if self.clamp_output > 0:
            out = torch.clamp(out, -self.clamp_output, self.clamp_output)
        return out


class LBSHead(nn.Module):
    """Predict linear blend skinning parameters from latent embeddings."""

    def __init__(self, latent_dim: int, output_dim: int, layer_width: int, num_layers: int) -> None:
        super().__init__()

        layers = [nn.Linear(latent_dim, layer_width), nn.ELU()]
        for _ in range(num_layers):
            layers.append(nn.Linear(layer_width, layer_width))
            layers.append(nn.ELU())
        layers.append(nn.Linear(layer_width, output_dim))
        self.net = nn.Sequential(*layers)

    def forward(self, latent_emb: torch.Tensor) -> torch.Tensor:
        return self.net(latent_emb)


def _grid_decoder_args(main, overrides):
    """The two grid heads share DiT settings but can carry distinct conditioning."""
    return dict(
        latent_dim=main.latent_dim,
        feature_dim=main.feature_dim,
        num_blocks=main.num_blocks,
        n_heads=main.n_heads,
        num_pos_freqs=main.get("num_pos_freqs", 16),
        use_skip_connection=main.get("use_skip_connection", False),
        encoder_feature_dim=main.get("encoder_feature_dim", 512),
        use_qk_norm=main.get("use_qk_norm", False),
        style=overrides.get("style", main.get("style")),
        time_encoder_cfg=overrides.get("time_encoder", main.get("time_encoder")),
    )


def _build_spring_decoder(cfg):
    spring = cfg.decoders.spring_mass
    return SpringDecoder(
        vector_channels=spring.vector_channels,
        latent_dim=spring.latent_dim,
        feature_dim=spring.feature_dim,
        num_blocks=spring.num_blocks,
        n_heads=spring.n_heads,
        use_qk_norm=spring.get("use_qk_norm", False),
        style=cfg.decoders.main.get("style"),
    )


def build_encoder(cfg):
    if cfg.encoder.get("type", "grid") != "grid":
        raise ValueError("Only the grid encoder is supported.")
    options = {key: value for key, value in cfg.encoder.items() if key != "type"}
    return GridEncoder(**options)


def build_models(cfg):
    """Build the active components in checkpoint order, before device or DDP wrapping."""
    main = cfg.decoders.main
    models = {"encoder": build_encoder(cfg)}

    mpm_heads = {}
    if cfg.get("enable_mpm", True):
        mpm_heads = {"mpm_cont": 3, "mpm_cat": cfg.data.mpm_output_channels - 3}
        models["mpm_decoder"] = PhysicsDiTDecoder(
            mpm_heads, max(mpm_heads.values()), **_grid_decoder_args(main, main)
        )
    if cfg.enable_lbs_elasticity:
        elasticity = cfg.decoders.lbs_elasticity
        if not elasticity.get("use_separate_decoder", True):
            raise ValueError("LBS elasticity requires a separate decoder.")
        # The original checkpoint pads both grid inputs to the widest active head.
        elasticity_channels = elasticity.out_channels
        input_channels = max(elasticity_channels, max(mpm_heads.values(), default=0))
        models["lbs_elasticity_decoder"] = PhysicsDiTDecoder(
            {"lbs_elasticity": elasticity_channels}, input_channels, **_grid_decoder_args(main, elasticity)
        )
    if cfg.enable_lbs:
        lbs = cfg.decoders.lbs
        models["lbs_head"] = LBSHead(
            latent_dim=models["encoder"].out_dim,
            output_dim=cfg.data.extensions.lbs_dim,
            layer_width=lbs.get("layer_width", 512),
            num_layers=lbs.get("num_layers", 4),
        )
    if cfg.enable_spring_mass:
        models["spring_mass_decoder"] = _build_spring_decoder(cfg)
    return models

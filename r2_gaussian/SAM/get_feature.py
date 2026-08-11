import os
import sys
import torch
import torch.nn as nn
import torch.nn.functional as F

from hydra import initialize_config_dir, compose
from hydra.core.global_hydra import GlobalHydra


def _default_medsam2_root() -> str:
    """Locate the MedSAM2 directory that ships with this repository.

    Resolution order:
      1. ``$MEDSAM2_ROOT`` environment variable (set by ``scripts/download_ckpts.sh`` or
         the user manually).
      2. ``<repo>/r2_gaussian/SAM/MedSAM2`` (default location when the user follows the
         install instructions in the README).
    """
    env_root = os.environ.get("MEDSAM2_ROOT")
    if env_root:
        return os.path.abspath(env_root)
    here = os.path.dirname(os.path.abspath(__file__))
    return os.path.join(here, "MedSAM2")


class SAM2FeatureExtractor(nn.Module):
    """Thin wrapper around MedSAM2's image encoder for AD-GS semantic regularization.

    The encoder produces a 352-channel feature map (concatenation of res1/res2/res3
    multi-scale outputs) that is consumed by the semantic regularization loss
    described in Sec. 3.3 of the paper. The encoder is frozen during training; the
    output features are used as a zero-shot anatomical prior.
    """

    def __init__(
        self,
        medsam2_root: str | None = None,
        model_cfg: str = "sam2.1_hiera_t512.yaml",
        checkpoint_name: str = "MedSAM2_latest.pt",
    ):
        super().__init__()
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

        # 1. Resolve MedSAM2 install location.
        self.medsam2_root = medsam2_root or _default_medsam2_root()
        config_dir = os.path.join(self.medsam2_root, "sam2", "configs")
        checkpoint_path = os.path.join(self.medsam2_root, "checkpoints", checkpoint_name)

        if not os.path.isdir(config_dir):
            raise FileNotFoundError(
                f"MedSAM2 config dir not found: {config_dir}\n"
                "Did you run `bash scripts/download_ckpts.sh` and set $MEDSAM2_ROOT?"
            )
        if not os.path.isfile(checkpoint_path):
            raise FileNotFoundError(
                f"MedSAM2 checkpoint not found: {checkpoint_path}\n"
                "Run `bash scripts/download_ckpts.sh` to download it."
            )

        if self.medsam2_root not in sys.path:
            sys.path.append(self.medsam2_root)

        from sam2.build_sam import build_sam2

        # Hydra may already be initialised by an earlier model; clear before re-use.
        if GlobalHydra.instance().is_initialized():
            GlobalHydra.instance().clear()

        with initialize_config_dir(config_dir=config_dir, version_base=None):
            self.model = build_sam2(model_cfg, checkpoint_path, device=self.device)

        self.image_encoder = self.model.image_encoder
        self.image_encoder.eval()
        for param in self.image_encoder.parameters():
            param.requires_grad = False

        # ImageNet normalisation parameters used internally by the SAM2 backbone.
        self.register_buffer(
            "pixel_mean", torch.Tensor([123.675, 116.28, 103.53]).view(1, 3, 1, 1)
        )
        self.register_buffer(
            "pixel_std", torch.Tensor([58.395, 57.12, 57.375]).view(1, 3, 1, 1)
        )

        self.to(self.device)

    def _preprocess(self, img_tensor: torch.Tensor) -> torch.Tensor:
        img_tensor = img_tensor.to(self.device)

        # Per-image min/max normalisation (matches the original AD-GS pipeline).
        img_min = img_tensor.min(dim=-1, keepdim=True)[0].min(dim=-2, keepdim=True)[0]
        img_max = img_tensor.max(dim=-1, keepdim=True)[0].max(dim=-2, keepdim=True)[0]
        img_tensor = (img_tensor - img_min) / (img_max - img_min + 1e-8)

        if img_tensor.dim() == 3:
            img_tensor = img_tensor.unsqueeze(0)

        img_resized = F.interpolate(
            img_tensor, (512, 512), mode="bilinear", align_corners=False
        )
        img_normalized = (img_resized * 255.0 - self.pixel_mean) / self.pixel_std
        return img_normalized

    @torch.no_grad()
    def get_features(self, img_tensor: torch.Tensor) -> torch.Tensor:
        """Encode a 2D projection and return the 352-channel semantic feature map."""
        img_tensor = img_tensor.to(self.device)
        x = self._preprocess(img_tensor)
        features = self.image_encoder(x)

        res1 = features["backbone_fpn"][0]    # [1, 32, 256, 256]
        res2 = features["backbone_fpn"][1]    # [1, 64, 128, 128]
        res3 = features["vision_features"]    # [1, 256, 64, 64]

        target_size = (128, 128)
        f1 = F.normalize(res1, p=2, dim=1)
        f2 = F.normalize(F.interpolate(res2, size=target_size, mode="bilinear"), p=2, dim=1)
        f3 = F.normalize(F.interpolate(res3, size=target_size, mode="bilinear"), p=2, dim=1)
        return torch.cat([f1, f2, f3], dim=1)  # 352 channels

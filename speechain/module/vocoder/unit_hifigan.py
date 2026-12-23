import json
from typing import Dict, List

import torch
import torch.nn as nn

from speechain.module.vocoder.hifigan import HiFiGAN
from speechain.utilbox.data_loading_util import load_model_state_dict
from speechain.utilbox.hub_util import resolve_hub_file

DEFAULT_VOCODER = (
    "facebook/unit_hifigan_mhubert_vp_en_es_fr_it3_400k_layer11_km1000_lj_dur"
    "@79e7ad43ce60bdc1b820156fbcfa253b27f35f60"
)


class UnitDurationPredictor(nn.Module):
    """The predictor of how many frames each unit lasts for.

    It recovers the durations lost by removing consecutive repeated units.
    """

    def __init__(
        self, input_dim: int, hidden_dim: int, kernel_size: int, dropout: float
    ):
        super().__init__()
        self.conv1 = nn.Sequential(
            nn.Conv1d(input_dim, hidden_dim, kernel_size, padding=kernel_size // 2),
            nn.ReLU(),
        )
        self.ln1 = nn.LayerNorm(hidden_dim)
        self.conv2 = nn.Sequential(
            nn.Conv1d(hidden_dim, hidden_dim, kernel_size, padding=kernel_size // 2),
            nn.ReLU(),
        )
        self.ln2 = nn.LayerNorm(hidden_dim)
        self.dropout = nn.Dropout(dropout)
        self.proj = nn.Linear(hidden_dim, 1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """

        Args:
            x: (batch, unit_num, input_dim)

        Returns: (batch, unit_num)
            The durations in the logarithmic scale.
        """
        x = self.dropout(self.ln1(self.conv1(x.transpose(1, 2)).transpose(1, 2)))
        x = self.dropout(self.ln2(self.conv2(x.transpose(1, 2)).transpose(1, 2)))
        return self.proj(x).squeeze(-1)


class UnitHiFiGAN(HiFiGAN):
    """The HiFi-GAN vocoder that synthesizes waveforms from discrete speech units.

    Its network structure is compatible with the pretrained unit vocoders of fairseq (CodeHiFiGAN).
    """

    def __init__(self, vocoder_conf: Dict):
        """

        Args:
            vocoder_conf: Dict
                The content of 'config.json' released with the pretrained unit vocoders.
        """
        for name in ["f0", "multispkr", "embedder_params"]:
            if vocoder_conf.get(name):
                raise NotImplementedError(
                    f"The unit vocoders conditioned on '{name}' are not supported!"
                )
        super().__init__(
            in_channels=vocoder_conf["model_in_dim"],
            resblock_type=vocoder_conf["resblock"],
            resblock_dilation_sizes=vocoder_conf["resblock_dilation_sizes"],
            resblock_kernel_sizes=vocoder_conf["resblock_kernel_sizes"],
            upsample_kernel_sizes=vocoder_conf["upsample_kernel_sizes"],
            upsample_initial_channel=vocoder_conf["upsample_initial_channel"],
            upsample_factors=vocoder_conf["upsample_rates"],
            padding_mode="zeros",
        )
        self.sample_rate = vocoder_conf["sampling_rate"]
        # the name 'dict' is the one used in the pretrained checkpoints
        self.dict = nn.Embedding(
            vocoder_conf["num_embeddings"], vocoder_conf["embedding_dim"]
        )

        dur_conf = vocoder_conf.get("dur_predictor_params")
        self.dur_predictor = (
            UnitDurationPredictor(
                input_dim=dur_conf["encoder_embed_dim"],
                hidden_dim=dur_conf["var_pred_hidden_dim"],
                kernel_size=dur_conf["var_pred_kernel_size"],
                dropout=dur_conf["var_pred_dropout"],
            )
            if dur_conf is not None
            else None
        )

    @classmethod
    def from_pretrained(
        cls,
        vocoder: str = DEFAULT_VOCODER,
        checkpoint: str = "model.pt",
        device: torch.device = None,
        trust_checkpoint: bool = False,
    ) -> "UnitHiFiGAN":
        """Load a pretrained unit vocoder.

        Args:
            vocoder: str
                The name of a repository on HuggingFace Hub or the path of a local folder. There must be 'config.json'
                and the checkpoint file in it.
            checkpoint: str
                The name of the checkpoint file.
            device: torch.device
                The device where the vocoder is placed.
            trust_checkpoint: bool
                Whether to load the checkpoint in the unsafe mode if the safe mode fails.
        """
        with open(resolve_hub_file(vocoder, "config.json"), encoding="utf-8") as f:
            model = cls(json.load(f))
        state_dict = load_model_state_dict(
            resolve_hub_file(vocoder, checkpoint),
            map_location="cpu",
            trust_checkpoint=trust_checkpoint,
        )
        model.load_state_dict(state_dict["generator"])
        model.remove_weight_norm()
        model.requires_grad_(False)
        return model.to(device).eval()

    @torch.no_grad()
    def synthesize(
        self, units: List[List[int]], predict_duration: bool = True
    ) -> List[torch.Tensor]:
        """Synthesize the waveforms of the given unit sequences.

        The sequences are processed one by one because the outputs near the end of a sequence are affected by padding.

        Args:
            units: List[List[int]]
                The unit sequences.
            predict_duration: bool
                Whether to predict the duration of each unit. It should be True if the consecutive repeated units have
                been removed from your unit sequences.

        Returns: List[torch.Tensor]
            The waveform of each unit sequence in the shape of (sample_num,).
        """
        assert (
            not predict_duration or self.dur_predictor is not None
        ), "Your vocoder doesn't have a duration predictor, so please give predict_duration=False!"

        wavs = []
        for unit in units:
            embed = self.dict(torch.tensor([unit], device=self.dict.weight.device))
            if predict_duration:
                duration = torch.round(torch.exp(self.dur_predictor(embed)) - 1)
                embed = embed.repeat_interleave(
                    duration.long().clamp(min=1).squeeze(0), dim=1
                )
            wavs.append(self(embed.transpose(1, 2)).flatten())
        return wavs

from typing import List

import torch
from transformers import HubertModel

from speechain.module.abs import Module
from speechain.utilbox.hub_util import resolve_hub_file, split_revision
from speechain.utilbox.kmeans_util import load_kmeans_centroids

# the revision is fixed because the units must be the same as the ones used to train the models
DEFAULT_ENCODER = "voidful/mhubert-base@5467c9bef3fd7af3416b7cebc999f4f7ca966169"
DEFAULT_KMEANS = "mhubert_base_vp_en_es_fr_it3_L11_km1000.bin"


class Speech2Unit(Module):
    """The frontend that turns speech waveforms into discrete speech units.

    The hidden vectors of a pretrained self-supervised speech encoder are quantized into the indices of their nearest
    K-means centroids. The default configuration gives the units of multilingual HuBERT (50 units per second, 1000
    clusters) that match the default unit vocoder in speechain/module/vocoder/unit_hifigan.py.
    """

    def module_init(
        self,
        encoder: str = DEFAULT_ENCODER,
        kmeans: str = DEFAULT_KMEANS,
        layer: int = 11,
        sample_rate: int = 16000,
        normalize: bool = False,
    ):
        """

        Args:
            encoder: str
                The name of a repository on HuggingFace Hub or the path of a local folder where the pretrained HuBERT
                model is placed. The former may be followed by '@' and a commit hash.
            kmeans: str
                The name of the K-means model file in `encoder`. An absolute path is also acceptable if the K-means
                model is placed somewhere else.
            layer: int
                The encoder layer whose outputs are quantized. The layers behind it are removed.
            sample_rate: int
                The sampling rate of the input waveforms.
            normalize: bool
                Whether to normalize each waveform to zero mean and unit variance.
        """
        source, revision = split_revision(encoder)
        self.encoder = HubertModel.from_pretrained(source, revision=revision)
        self.encoder.encoder.layers = self.encoder.encoder.layers[:layer]
        # the encoders with pre-normalization normalize the outputs of their last layer, which is not the target layer
        if self.encoder.config.do_stable_layer_norm:
            self.encoder.encoder.layer_norm = torch.nn.Identity()
        self.register_buffer("centroids", self.load_centroids(encoder, kmeans))

        self.sample_rate = sample_rate
        self.normalize = normalize
        self.output_size = self.centroids.size(0)

        # the units are only extracted by the pretrained encoder, which is never trained
        self.requires_grad_(False)
        self.eval()

    @staticmethod
    def load_centroids(
        encoder: str = DEFAULT_ENCODER, kmeans: str = DEFAULT_KMEANS
    ) -> torch.Tensor:
        """Load the K-means centroids without building the encoder.

        Please refer to `module_init()` for the arguments.
        """
        return load_kmeans_centroids(resolve_hub_file(encoder, kmeans))

    def train(self, mode: bool = True):
        """The encoder always stays in the evaluation mode to get deterministic
        units."""
        return super().train(False)

    @torch.no_grad()
    def forward(self, wav: torch.Tensor, wav_len: torch.Tensor) -> List[List[int]]:
        """

        Args:
            wav: (batch, wav_maxlen) or (batch, wav_maxlen, 1)
                The waveforms padded at the end.
            wav_len: (batch,)
                The lengths of the waveforms.

        Returns: List[List[int]]
            The units of each waveform. Consecutive repeated units are retained.
        """
        if wav.dim() == 3:
            wav = wav.squeeze(-1)

        units = []
        # the waveforms are processed one by one because the group normalization in the encoder is affected by padding
        for i in range(wav.size(0)):
            curr_wav = wav[i, : int(wav_len[i])].unsqueeze(0)
            if self.normalize:
                curr_wav = torch.nn.functional.layer_norm(curr_wav, curr_wav.shape)
            hidden = self.encoder(curr_wav).last_hidden_state.squeeze(0)
            distance = torch.cdist(hidden.float(), self.centroids)
            units.append(distance.argmin(dim=-1).tolist())
        return units

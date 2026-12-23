from typing import List, Tuple

import torch
from transformers import AutoModelForCausalLM, PretrainedConfig

from speechain.module.abs import Module
from speechain.utilbox.hub_util import split_revision


def pad_token_lists(
    token_lists: List[List[int]],
    pad_token: int,
    device: torch.device = None,
    pad_left: bool = False,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Arrange token sequences with different lengths into a matrix.

    Args:
        token_lists: List[List[int]]
            The token sequences.
        pad_token: int
            The token used for padding.
        device: torch.device
            The device where the returned tensors are placed.
        pad_left: bool
            Whether to pad the sequences at the beginning rather than the end.

    Returns: (batch, token_maxlen), (batch, token_maxlen)
        The padded token matrix and the mask matrix where the real tokens are True.
    """
    max_len = max(len(tokens) for tokens in token_lists)
    padded, mask = [], []
    for tokens in token_lists:
        padding, real = [pad_token] * (max_len - len(tokens)), [True] * len(tokens)
        padded.append(padding + tokens if pad_left else tokens + padding)
        false = [False] * len(padding)
        mask.append(false + real if pad_left else real + false)
    return torch.tensor(padded, device=device), torch.tensor(mask, device=device)


class CausalLMDecoder(Module):
    """The decoder-only Transformer built by HuggingFace Transformers.

    Any causal language model supported by `AutoModelForCausalLM` can be used as long as its logits are directly given by
    the output layer. Its vocabulary is extended by the tokens of your own, so the new tokens and the original ones are
    placed in the same embedding matrix.
    """

    def module_init(
        self,
        config: PretrainedConfig,
        vocab_size: int,
        gradient_checkpointing: bool = False,
    ):
        """

        Args:
            config: PretrainedConfig
                The configuration of the pretrained language model.
            vocab_size: int
                The size of the vocabulary after extension.
            gradient_checkpointing: bool
                Whether to recompute the intermediate results during back-propagation to save GPU memory.
        """
        config.vocab_size = vocab_size
        self.lm = self.build_lm(config)
        if gradient_checkpointing:
            self.lm.gradient_checkpointing_enable()
        self.output_size = vocab_size

    @staticmethod
    def build_lm(config: PretrainedConfig):
        # the parameters must be in the full precision for mixed-precision training
        return AutoModelForCausalLM.from_config(config, dtype=torch.float32)

    def load_pretrained(self, pretrained_lm: str):
        """Load the pretrained parameters. The embedding vectors of the new tokens are
        initialized around the mean of the pretrained ones.

        Args:
            pretrained_lm: str
                The name or path of the pretrained language model in the HuggingFace format. The name may be
                followed by '@' and a commit hash. If the current model has
                fewer layers, only the bottom layers of the pretrained model will be loaded.
        """
        source, revision = split_revision(pretrained_lm)
        lm = AutoModelForCausalLM.from_pretrained(
            source,
            revision=revision,
            num_hidden_layers=self.lm.config.num_hidden_layers,
            dtype=torch.float32,
        )
        # `predict()` only uses the output layer, so it is wrong for the models that rescale or clip the logits
        tokens = torch.arange(8).unsqueeze(0)
        with torch.no_grad():
            hidden = lm.base_model(tokens).last_hidden_state
            logits = lm.get_output_embeddings()(hidden)
            if not torch.allclose(logits, lm(tokens).logits, atol=1e-2):
                raise NotImplementedError(
                    f"{type(lm).__name__} is not supported because it changes the logits after the output layer!"
                )
        lm.resize_token_embeddings(self.output_size)
        self.lm.load_state_dict(lm.state_dict())

    @torch.no_grad()
    def init_embeddings(self, first_token: int, features: torch.Tensor):
        """Initialize the embedding vectors of consecutive new tokens by the features
        that describe them.

        The features are projected to the embedding space by a random orthogonal matrix, so the tokens with similar
        features have similar embedding vectors. The mean and scale of the embedding vectors of the previous tokens are
        retained.

        Args:
            first_token: int
                The first token to be initialized. All the tokens before it act as the reference.
            features: (token_num, feat_dim)
                The feature vectors of the tokens.
        """
        features = (features - features.mean(dim=0)) / features.std(dim=0).clamp(1e-5)
        # tied embedding matrices are only initialized once
        matrices = {
            self.lm.get_input_embeddings().weight,
            self.lm.get_output_embeddings().weight,
        }
        for matrix in matrices:
            mean = matrix[:first_token].mean(dim=0)
            scale = (matrix[:first_token] - mean).norm(dim=-1).mean()
            projection = torch.empty(features.size(1), matrix.size(1))
            torch.nn.init.orthogonal_(projection)
            vectors = features.float().cpu() @ projection
            vectors = vectors / vectors.norm(dim=-1).mean() * scale.cpu()
            matrix[first_token : first_token + len(features)] = mean + vectors.to(mean)

    def reset_parameters(self):
        """Initialize the parameters in the way of the original language model."""
        self.lm.load_state_dict(self.build_lm(self.lm.config).state_dict())

    def forward(self, tokens: torch.Tensor) -> torch.Tensor:
        """

        Args:
            tokens: (batch, token_maxlen)
                The token sequences padded at the end. No attention mask is needed because the padded tokens are behind
                the real ones and thus invisible to them in a causal language model.

        Returns: (batch, token_maxlen, hidden_size)
            The hidden vectors of the last layer.
        """
        return self.lm.base_model(input_ids=tokens, use_cache=False).last_hidden_state

    def predict(
        self, hidden: torch.Tensor, token_slice: Tuple[int, int]
    ) -> torch.Tensor:
        """Predict the next tokens in a slice of the vocabulary.

        Args:
            hidden: (..., hidden_size)
                The hidden vectors given by `forward()`.
            token_slice: Tuple[int, int]
                The first token and the one after the last token in the slice.

        Returns: (..., token_slice[1] - token_slice[0])
            The logits of the tokens in the slice.
        """
        start, end = token_slice
        output_layer = self.lm.get_output_embeddings()
        return torch.nn.functional.linear(
            hidden,
            output_layer.weight[start:end],
            output_layer.bias[start:end] if output_layer.bias is not None else None,
        )

    def predict_targets(
        self,
        inputs: List[List[int]],
        targets: List[List[int]],
        token_slice: Tuple[int, int],
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """Predict each token in the target sequences by all the tokens before it.

        Args:
            inputs: List[List[int]]
                The input token sequences.
            targets: List[List[int]]
                The target token sequences placed after the input ones.
            token_slice: Tuple[int, int]
                The slice of the vocabulary that the target tokens belong to.

        Returns: (target_token_num, token_slice[1] - token_slice[0]), (target_token_num,)
            The logits of all the target tokens in the batch and the positions of these tokens in the slice.
        """
        tokens, _ = pad_token_lists(
            [i + t for i, t in zip(inputs, targets)],
            pad_token=token_slice[0],
            device=next(self.parameters()).device,
        )
        # the hidden vector of each token is used to predict the next one
        rows, cols = torch.tensor(
            [
                (row, len(inputs[row]) + col - 1)
                for row, target in enumerate(targets)
                for col in range(len(target))
            ],
            device=tokens.device,
        ).unbind(dim=1)
        logits = self.predict(self(tokens)[rows, cols], token_slice)
        return logits, tokens[rows, cols + 1] - token_slice[0]

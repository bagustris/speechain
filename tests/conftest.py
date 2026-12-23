"""The fixtures shared by all the tests."""

import os

import pytest

# the paths in the toolkit are resolved by this environment variable
os.environ.setdefault(
    "SPEECHAIN_ROOT", os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
)


@pytest.fixture(scope="session")
def tiny_lm(tmp_path_factory) -> str:
    """The folder of a tiny pretrained language model in the HuggingFace format, so that
    no test needs to download anything."""
    pytest.importorskip("transformers")
    from tokenizers import Tokenizer, decoders, models, pre_tokenizers, trainers
    from transformers import (
        AutoModelForCausalLM,
        PreTrainedTokenizerFast,
        Qwen2Config,
    )

    path = str(tmp_path_factory.mktemp("tiny_lm"))
    tokenizer = Tokenizer(models.BPE())
    tokenizer.pre_tokenizer = pre_tokenizers.ByteLevel(add_prefix_space=False)
    tokenizer.decoder = decoders.ByteLevel()
    trainer = trainers.BpeTrainer(
        vocab_size=300,
        initial_alphabet=pre_tokenizers.ByteLevel.alphabet(),
        special_tokens=["<|endoftext|>"],
        show_progress=False,
    )
    tokenizer.train_from_iterator(["the speech chain listens while speaking"], trainer)
    PreTrainedTokenizerFast(
        tokenizer_object=tokenizer, eos_token="<|endoftext|>"
    ).save_pretrained(path)

    # the embedding matrix is larger than the vocabulary like the real models
    config = Qwen2Config(
        vocab_size=320,
        hidden_size=32,
        intermediate_size=64,
        num_hidden_layers=2,
        num_attention_heads=4,
        num_key_value_heads=2,
        tie_word_embeddings=True,
    )
    AutoModelForCausalLM.from_config(config).save_pretrained(path)
    return path


@pytest.fixture(scope="session")
def tiny_unit_encoder(tmp_path_factory) -> str:
    """The folder of a tiny HuBERT model and its K-means model with 20 clusters."""
    transformers = pytest.importorskip("transformers")
    import numpy as np
    import torch

    path = tmp_path_factory.mktemp("tiny_unit_encoder")
    config = transformers.HubertConfig(
        hidden_size=16,
        num_hidden_layers=3,
        num_attention_heads=2,
        intermediate_size=32,
        conv_dim=(8, 8),
        conv_kernel=(10, 8),
        conv_stride=(5, 4),
        num_conv_pos_embeddings=4,
        num_conv_pos_embedding_groups=2,
    )
    torch.manual_seed(0)
    transformers.HubertModel(config).save_pretrained(path)
    centroids = np.random.default_rng(0).normal(size=(20, 16)).astype(np.float32)
    np.save(path / "kmeans.npy", centroids)
    return str(path)


@pytest.fixture(scope="session")
def tiny_unit_vocoder(tmp_path_factory) -> str:
    """The folder of a tiny unit vocoder with 20 units where each frame lasts for 8
    samples."""
    import json

    import torch

    from speechain.module.vocoder.unit_hifigan import UnitHiFiGAN

    path = tmp_path_factory.mktemp("tiny_unit_vocoder")
    conf = dict(
        model_in_dim=8,
        resblock="1",
        resblock_dilation_sizes=[[1, 3, 5]],
        resblock_kernel_sizes=[3],
        upsample_kernel_sizes=[8, 4],
        upsample_initial_channel=16,
        upsample_rates=[4, 2],
        sampling_rate=16000,
        num_embeddings=20,
        embedding_dim=8,
        dur_predictor_params=dict(
            encoder_embed_dim=8,
            var_pred_hidden_dim=8,
            var_pred_kernel_size=3,
            var_pred_dropout=0.5,
        ),
    )
    (path / "config.json").write_text(json.dumps(conf))
    torch.manual_seed(0)
    torch.save(dict(generator=UnitHiFiGAN(conf).state_dict()), path / "model.pt")
    return str(path)

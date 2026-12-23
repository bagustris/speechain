import pytest

torch = pytest.importorskip("torch")
transformers = pytest.importorskip("transformers")

from speechain.module.decoder.causal_lm import CausalLMDecoder

VOCAB_SIZE = 360


@pytest.fixture
def decoder(tiny_lm):
    config = transformers.AutoConfig.from_pretrained(tiny_lm)
    decoder = CausalLMDecoder(config=config, vocab_size=VOCAB_SIZE)
    decoder.load_pretrained(tiny_lm)
    return decoder.eval()


class TestCausalLMDecoder:
    def test_pretrained_parameters(self, decoder, tiny_lm):
        lm = transformers.AutoModelForCausalLM.from_pretrained(tiny_lm)
        embedding = decoder.lm.get_input_embeddings().weight
        assert embedding.shape == (VOCAB_SIZE, 32)
        torch.testing.assert_close(
            embedding[:320], lm.get_input_embeddings().weight.detach()
        )
        # the embedding matrix is still tied after vocabulary extension
        assert decoder.lm.get_output_embeddings().weight is embedding
        # the original tokens have the same probabilities as those of the pretrained model
        tokens = torch.randint(320, (2, 10))
        with torch.no_grad():
            logits = decoder.predict(decoder(tokens), (0, 320))
            torch.testing.assert_close(logits, lm(tokens).logits)

    def test_fewer_layers(self, tiny_lm):
        config = transformers.AutoConfig.from_pretrained(tiny_lm)
        config.num_hidden_layers = 1
        decoder = CausalLMDecoder(config=config, vocab_size=VOCAB_SIZE)
        decoder.load_pretrained(tiny_lm)
        assert len(decoder.lm.base_model.layers) == 1

    def test_unsupported_logits(self, tmp_path):
        """Granite divides its logits by a constant."""
        config = transformers.GraniteConfig(
            vocab_size=100,
            hidden_size=32,
            intermediate_size=64,
            num_hidden_layers=1,
            num_attention_heads=4,
            num_key_value_heads=2,
            logits_scaling=8.0,
            bos_token_id=1,
            eos_token_id=2,
            pad_token_id=0,
        )
        transformers.GraniteForCausalLM(config).save_pretrained(tmp_path)
        decoder = CausalLMDecoder(config=config, vocab_size=120)
        with pytest.raises(NotImplementedError, match="GraniteForCausalLM"):
            decoder.load_pretrained(str(tmp_path))

    def test_padding_is_invisible(self, decoder):
        tokens = torch.randint(VOCAB_SIZE, (1, 6))
        padded = torch.nn.functional.pad(tokens, (0, 4), value=7)
        with torch.no_grad():
            torch.testing.assert_close(decoder(padded)[:, :6], decoder(tokens))

    def test_predict_is_a_slice_of_all_the_logits(self, decoder):
        tokens = torch.randint(VOCAB_SIZE, (1, 6))
        with torch.no_grad():
            logits = decoder.lm(tokens).logits
            sliced_logits = decoder.predict(decoder(tokens), (100, 130))
        torch.testing.assert_close(sliced_logits, logits[..., 100:130])

    def test_gradient_checkpointing_has_the_same_gradients(self, tiny_lm):
        tokens, grads = torch.randint(VOCAB_SIZE, (2, 6)), []
        for gradient_checkpointing in [False, True]:
            decoder = CausalLMDecoder(
                config=transformers.AutoConfig.from_pretrained(tiny_lm),
                vocab_size=VOCAB_SIZE,
                gradient_checkpointing=gradient_checkpointing,
            )
            decoder.load_pretrained(tiny_lm)
            torch.manual_seed(0)
            decoder.init_embeddings(320, torch.arange(80.0).view(40, 2).sin())
            decoder.train()
            decoder(tokens).pow(2).mean().backward()
            grads.append([param.grad for param in decoder.parameters()])
        for grad, checkpointing_grad in zip(*grads):
            torch.testing.assert_close(grad, checkpointing_grad)

    def test_init_embeddings(self, decoder):
        embedding = decoder.lm.get_input_embeddings().weight
        origin = embedding.detach().clone()
        features = torch.randn(30, 8) * torch.arange(1.0, 9.0)
        decoder.init_embeddings(325, features)
        # only the specified tokens are changed
        torch.testing.assert_close(embedding[:325].detach(), origin[:325])
        torch.testing.assert_close(embedding[355:].detach(), origin[355:])
        # the relative distances among the tokens are retained
        features = (features - features.mean(dim=0)) / features.std(dim=0)
        distances = torch.pdist(features)
        new_distances = torch.pdist(embedding[325:355].detach())
        ratio = new_distances / distances
        torch.testing.assert_close(ratio, ratio.mean().expand_as(ratio))
        # the new tokens have the same scale as the previous ones
        mean = origin[:325].mean(dim=0)
        new_scale = (embedding[325:355].detach() - mean).norm(dim=-1).mean()
        torch.testing.assert_close(new_scale, (origin[:325] - mean).norm(dim=-1).mean())

    def test_reset_parameters(self, decoder):
        origin = decoder.lm.get_input_embeddings().weight.detach().clone()
        decoder.reset_parameters()
        embedding = decoder.lm.get_input_embeddings().weight
        assert not torch.allclose(embedding, origin)
        std = decoder.lm.config.initializer_range
        assert embedding.std().item() == pytest.approx(std, rel=0.1)

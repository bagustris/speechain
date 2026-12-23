# Unified Speech Chain by a Single Language Model

This recipe is based on the following paper (see [Citation](#citation)):

> T. Q. Chung, B. T. Atmaja, and S. Sakti, "Speak Better via Simultaneous Listening and Speaking in Unified Decoder-Only LLMs," *APSIPA ASC*, 2026.

It trains one decoder-only language model for both ASR and TTS. The speech is represented by discrete units, so both tasks are next-token prediction on different orders of the same data:

| Task | Input | Output |
| --- | --- | --- |
| TTS | `<bos_text>` text `<bos_phn>` phonemes `<bos_unit>` | units `<eos_unit>` |
| ASR | `<bos_unit>` units `<bos_text>` | text `<eos_text>` |

* **Backbone:** any causal language model of HuggingFace Transformers (Qwen2.5-0.5B by default). Its vocabulary is extended by the new tokens, so none of them shares an embedding vector with a text token.
* **Speech units:** the 11th layer of multilingual HuBERT quantized into 1000 clusters (50 units per second). Consecutive repeated units are merged.
* **Vocoder:** a unit HiFi-GAN that predicts the duration of each unit.
* **Speech chain in training:** both losses are optimized together. Unlabeled speech and text are labeled by the model itself and only train the direction that predicts the real data.
* **Speech chain in inference:** the candidates of one direction are reranked by how well the other direction recovers the input from them.

👆[Back to the recipe page](https://github.com/bagustris/SpeeChain/tree/main/recipes#recipes)

## Table of Contents
1. [Data Preparation](#data-preparation)
2. [Training and Testing](#training-and-testing)
3. [Evaluation](#evaluation)
4. [Learning from Unlabeled Data](#learning-from-unlabeled-data)
5. [Results](#results)
6. [Configurations](#configurations)
7. [Notes](#notes)
8. [Citation](#citation)

## Data Preparation

All the commands are executed in the root path of the toolkit. `LJSpeech-1.1` must be decompressed on your disk first (`bash data/ljspeech/run.sh` does this for you).

```bash
data=${SPEECHAIN_ROOT}/data/ljspeech/data/speech_chain

# random split (80% training, 10% validation, 10% test) and the metadata files
${SPEECHAIN_PYTHON} data/ljspeech/speech_chain_meta_generator.py --src_path /path/to/LJSpeech-1.1 --tgt_path ${data}

# speech units (about 3 minutes on an RTX 5090)
for subset in train valid test; do
  ${SPEECHAIN_PYTHON} speechain/datasets/pyscripts/unit_extractor.py --idx2wav ${data}/${subset}/idx2wav
done
```

👆[Back to the table of contents](#table-of-contents)

## Training and Testing

```bash
# the speech chain
bash recipes/unified_speechain/ljspeech/run.sh --exp_cfg qwen2.5-0.5b_chain
# the TTS-only baseline
bash recipes/unified_speechain/ljspeech/run.sh --exp_cfg qwen2.5-0.5b_tts
```

Testing produces the waveforms (`idx2wav`) and transcripts (`idx2text`) in `recipes/unified_speechain/ljspeech/exp/{exp_cfg}/{infer_cfg}/latest/test/`. The trained model can be applied to your own inputs by [standalone inference](https://github.com/bagustris/SpeeChain/blob/main/docs/inference.md).

👆[Back to the table of contents](#table-of-contents)

## Evaluation

The reports of the testing stage average the error rates of utterances. The error rates in papers are usually calculated on the whole corpus after text normalization, which is done by the script below. The synthetic speech is transcribed by Whisper-large-v2.

```bash
ref=data/ljspeech/data/speech_chain/test/idx2raw_text
exp=recipes/unified_speechain/ljspeech/exp/qwen2.5-0.5b_chain

${SPEECHAIN_PYTHON} speechain/pyscripts/error_rate_evaluator.py --idx2ref ${ref} --idx2wav ${exp}/tts_rerank/latest/test/idx2wav
${SPEECHAIN_PYTHON} speechain/pyscripts/error_rate_evaluator.py --idx2ref ${ref} --idx2hypo ${exp}/asr_rerank/latest/test/idx2text
```

👆[Back to the table of contents](#table-of-contents)

## Learning from Unlabeled Data

### Half of the training set is unlabeled
```bash
run="bash recipes/unified_speechain/ljspeech/run.sh"
# 1. train the model by the labeled half
${run} --exp_cfg 50-qwen2.5-0.5b_chain
# 2. label the other half: text of the unlabeled speech and units of the unlabeled text
for infer in asr_rerank tts_label; do
  ${run} --exp_cfg 50-qwen2.5-0.5b_chain --train false --data_cfg label_part3+part4 --infer_cfg config/infer/unified_speechain/${infer}.yaml
done
# 3. train a new model by both halves
${run} --exp_cfg 50+50-qwen2.5-0.5b_chain
```
For the other ratios, please change `labeled_parts` in the experimental configurations and the parts in `data_cfg/label_part3+part4.yaml`.

### Additional text
Most of the ASR errors come from the words that are rare in the training set. They can be learned from additional text whose speech is synthesized by the TTS direction.
```bash
libritts=${SPEECHAIN_ROOT}/data/libritts/data
# 1. get the text of LibriTTS in the natural format and select the sentences rich in rare words
${SPEECHAIN_PYTHON} data/libritts/meta_generator.py --src_path ${libritts}/wav --tgt_path ${libritts}/raw_text --txt_format raw --subsets train-clean-100,train-clean-360
${SPEECHAIN_PYTHON} speechain/datasets/pyscripts/text_selector.py \
  --idx2text ${libritts}/raw_text/train-clean-100/idx2raw_text ${libritts}/raw_text/train-clean-360/idx2raw_text \
  --idx2labeled_text ${data}/train/idx2raw_text --idx2held_out_text ${data}/valid/idx2raw_text ${data}/test/idx2raw_text \
  --save_path ${data}/libritts_text
# 2. synthesize the units
${run} --exp_cfg qwen2.5-0.5b_chain --train false --data_cfg label_libritts-text --infer_cfg config/infer/unified_speechain/tts_label.yaml
# 3. train a new model
${run} --exp_cfg 100+libritts-text-qwen2.5-0.5b_chain
```
The sentences that share 6 consecutive words with the validation or test data are never selected.

👆[Back to the table of contents](#table-of-contents)

## Results

`qwen2.5-0.5b_chain` on the 1310 utterances of the test set, calculated by the commands in [Evaluation](#evaluation). It was trained once (`seed: 0`), and the brackets are the 95% confidence intervals over the utterances.

| Task | Input | WER (%) | CER (%) |
| --- | --- | --- | --- |
| ASR (`asr_rerank`) | natural speech | 7.73 [7.21, 8.26] | 3.90 [3.61, 4.19] |
| TTS (`tts_rerank`) | synthetic speech transcribed by Whisper | 7.77 [4.75, 11.53] | 5.12 [2.33, 8.64] |
| - | natural speech transcribed by Whisper | 3.81 [2.15, 6.85] | 1.98 [0.73, 4.34] |

The intervals of the last two rows are wide because Whisper sometimes repeats a phrase until its maximum length. This happened to 4 synthetic utterances and 1 natural one. The WERs without them are 4.33 and 2.37.

The effect of reranking on the validation set:

| Task | Beam search only | With the reverse direction |
| --- | --- | --- |
| ASR (1310 utterances) | 9.35 | 7.96 |
| TTS (300 utterances) | 4.13 | 3.88 (not a significant difference) |

With `qwen3-0.6b_chain`, the WER of ASR on the validation set is reduced from 7.96 to 7.35. Its TTS has no result because the evaluation ran out of GPU memory. The batch size for testing has been reduced since then. The other configurations have been tested by a tiny model but not trained to the end yet, so there is no result of them here.

👆[Back to the table of contents](#table-of-contents)

## Configurations

| `exp_cfg` | Training data | Difference |
| --- | --- | --- |
| `qwen2.5-0.5b_chain` | 100% | - |
| `qwen3-0.6b_chain` | 100% | a newer and larger backbone; smaller batches to fit into 32GB |
| `qwen2.5-0.5b_tts` | 100% | only the TTS loss |
| `qwen2.5-0.5b_chain_no-phn` | 100% | no phonemes in the input of TTS |
| `50-qwen2.5-0.5b_chain` | 50% | - |
| `50+50-qwen2.5-0.5b_chain` | 50% + 50% labeled by the model | - |
| `100+libritts-text-qwen2.5-0.5b_chain` | 100% + 30000 sentences of LibriTTS | - |

The backbone can be replaced by changing `backbone`. The commit hash behind `@` fixes the version of the model on HuggingFace Hub, so please replace or remove it together with the name. Larger ones may need a smaller `batch_len` and a larger `accum_grad`, as in `qwen3-0.6b_chain`. `backbone_conf` in `customize_conf` changes its structure, e.g., `num_hidden_layers: 12` only uses the bottom 12 layers.

👆[Back to the table of contents](#table-of-contents)

## Notes
* **License:** the default unit vocoder (`facebook/unit_hifigan_mhubert_vp_en_es_fr_it3_400k_layer11_km1000_lj_dur`) is released under CC-BY-NC-4.0, so the synthetic waveforms cannot be used commercially. Please train your own vocoder or give another one by `vocoder_conf` if this matters to you.
* **GPU memory:** the default configuration needs a GPU with 32GB memory. `PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True` reduces the memory from about 30GB to 24GB. You can also give `gradient_checkpointing: True` in `customize_conf`, or reduce `batch_len` and increase `accum_grad` by the same factor. `batches_per_epoch` must also be increased by this factor if it is given.
* **Dependencies:** this recipe needs `transformers>=5.0`. It is tested with 5.24.1.

👆[Back to the table of contents](#table-of-contents)

## Citation
If you use this recipe, please cite the original paper:

```bibtex
@inproceedings{chung2026speak,
  title     = {Speak Better via Simultaneous Listening and Speaking in Unified Decoder-Only {LLMs}},
  author    = {Chung, T. Q. and Atmaja, Bagus Tris and Sakti, Sakriani},
  booktitle = {Proc. Asia-Pacific Signal and Information Processing Association Annual Summit and Conference (APSIPA ASC)},
  address   = {Bangkok, Thailand},
  year      = {2026}
}
```

This recipe is a new implementation rather than a reproduction of the paper. For example, the speech units have their own tokens, the input of TTS contains phonemes, and the candidates are reranked by the reverse direction. The vocoder and data split are also different, so the numbers in [Results](#results) should not be regarded as those of the paper.

👆[Back to the table of contents](#table-of-contents)

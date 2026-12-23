#!/bin/bash
# The launcher of the LLM-based speech chain on LJSpeech. All the arguments are passed to recipes/run.sh, e.g.,
#   bash recipes/unified_speechain/ljspeech/run.sh --exp_cfg qwen2.5-0.5b_chain --train true --test true

if [ -z "${SPEECHAIN_ROOT}" ] || [ -z "${SPEECHAIN_PYTHON}" ];then
  echo "Cannot find environmental variables SPEECHAIN_ROOT and SPEECHAIN_PYTHON.
  Please move to the root path of the toolkit and run envir_preparation.sh there!"
  exit 1
fi

bash "${SPEECHAIN_ROOT}/recipes/run.sh" --task unified_speechain --dataset ljspeech "$@"

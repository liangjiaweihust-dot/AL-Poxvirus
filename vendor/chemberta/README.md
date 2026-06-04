# ChemBERTa pretrained weights (bundled)

| Item | Value |
|------|--------|
| HuggingFace ID | `DeepChem/ChemBERTa-77M-MLM` |
| Download page | https://huggingface.co/DeepChem/ChemBERTa-77M-MLM |
| Local path (after setup) | `vendor/chemberta/DeepChem-ChemBERTa-77M-MLM/` |
| Config key | `model.chemberta_model_name` |
| Size | ~300 MB |

## Install

```bash
bash scripts/download_chemberta.sh
# China mirror:
# HF_ENDPOINT=https://hf-mirror.com bash scripts/download_chemberta.sh
```

Expected files: `config.json`, `tokenizer.json`, `pytorch_model.bin` or `model.safetensors`.

Or use one-shot setup:

```bash
bash scripts/setup_models.sh
```

This writes `config/active_config.json` pointing at the local snapshot.

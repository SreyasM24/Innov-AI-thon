# Weights

**Download:** https://www.kaggle.com/datasets/parshulakshman/weights-h1-h2-base/versions/1

Put the three folders in `weights/`:

| Folder | What it is | Parameters |
|---|---|---|
| `weights/base` | Qwen/Qwen3-1.7B, unchanged, revision `70d244cc86ccca08cf5af4e1e306ecf908b1ad5e` (Apache 2.0) | 1,720,574,976 |
| `weights/adapter_h1` | LoRA adapter C2 (called H1 in the code) | 17,432,576 |
| `weights/adapter_h2` | LoRA adapter D2 (called H2 in the code) | 17,432,576 |
| **Total** | Adapters stay unmerged; tied embeddings count once | **1,755,440,128** |

## SHA-256

The same hashes are in `weights_sha256.txt`. Check a download with `cd weights && sha256sum -c ../weights_sha256.txt`.

```
bb62d96923be94b1b0f7e40ede2fa049379bd1eb6c796a0fae06dd1a3279759f  adapter_h1/adapter_model.safetensors
ac3c5b97f2c6c4045386887698023b329b97a559cd39ad8e6767eb25260f3e67  adapter_h2/adapter_model.safetensors
169ad53ec313c3a34b06c0809216e4fc072cce444a5d4ff2b59690d064130ed5  base/model-00001-of-00002.safetensors
912becff8d60672aa8628ef08c05898d9adf17c2ad4ae3caf99b065622fdeff9  base/model-00002-of-00002.safetensors
```

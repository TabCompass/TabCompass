# Optional checkpoints

The Python and R packages contain no model weights. By default all supported tasks are prepared. Shared weights are acquired once. Users can request only one task or select local official files. For the three releases below TabCompass verifies file size and SHA-256 against the pinned release. Review the upstream terms before use.

| Model | Files | Source and terms |
| --- | --- | --- |
| TabICLv2, Soda team at Inria | tabicl-classifier-v2-20260212.ckpt and tabicl-regressor-v2-20260212.ckpt | [Pinned model card, BSD-3-Clause](https://huggingface.co/jingang/TabICL/blob/4dcd344ece2c00be9e831fdd35bed57b5ad83e19/README.md) · [Upstream copyright notice and license](https://github.com/soda-inria/tabicl/blob/d774fe12579d2e2a9458e4159aa58b78c33b6548/LICENSE) |
| TabDPT 1.3, Layer 6 | tabdpt1_3.safetensors for both tasks | [Pinned model release](https://huggingface.co/Layer6/TabDPT/tree/a5ca6e01c0fa09ec68c73e958e5199d1932abb3a) · [Apache-2.0](https://huggingface.co/Layer6/TabDPT/blob/a5ca6e01c0fa09ec68c73e958e5199d1932abb3a/LICENSE) |
| Kumo Tabular Small, NVIDIA | small/classifier.pt and small/regressor.pt | [Pinned model release](https://huggingface.co/nvidia/Kumo-Tabular/tree/c5893d418e162b9f841ae179dc767afefff73831) · [OpenMDW-1.1](https://huggingface.co/nvidia/Kumo-Tabular/blob/c5893d418e162b9f841ae179dc767afefff73831/LICENSE) |

Official checkpoints stay on the user's machine. Private fine-tunes belong in the separate custom model importer.

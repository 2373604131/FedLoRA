# Attribution and upstream references

This project originated from [AshwinRJ/Federated-Learning-PyTorch](https://github.com/AshwinRJ/Federated-Learning-PyTorch).
The original MIT license and copyright notice are retained in `LICENSE`.

The CLIP dependency is installed separately from
[OpenAI CLIP](https://github.com/openai/CLIP), commit
`d05afc436d78f1c48dc0dbf8e5980a9d471f35f6`. Its code, model weights, and license
are maintained by that project and are not bundled here.

The baseline implementations follow the public methods listed below. See
[`docs/protocol.md`](docs/protocol.md) for the adaptations.

- [LoRA-FAIR](https://github.com/jmbian/LoRA-FAIR), commit
  `6afb36c4d8ff9f7b5dce5fd4be7728d4f9467d5a`: server correction objective and defaults.
- [FedGraB](https://github.com/ZackZikaiXiao/FedGraB), revision `7394da67`:
  SGB/PID and BCE conventions. The training-frequency prior is an explicit
  adaptation in this repository.
- [FedYoYo](https://github.com/shanss132/FedYoYo/tree/fc6d728febb461ca46eedd142ef835b6c6572f88)
  supplies the reference for effective class counts and local distillation.
  The asset helper downloads only the upstream augmentation policy from that
  revision and checks its SHA-256 digest before use.
- [FedPuReL](https://github.com/shihaohou/FedPuReL): temperature alignment and
  gradient purification, implemented here under the common global-model protocol.
- [LIFT](https://github.com/shijxcs/LIFT): local logit-adjustment baseline.
- [MonoSoup](https://github.com/alirezaabdollahpour/MonoSoup): Auto Effective-Rank
  deployment baseline.
- [Adaptive Federated Optimization](https://arxiv.org/abs/2003.00295): FedAdam.

The ImageNet-LT helper uses the [classifier-balancing split lists](https://github.com/facebookresearch/classifier-balancing/tree/main/data/ImageNet_LT/),
the [CLIP class names](https://github.com/openai/CLIP/blob/main/notebooks/Prompt_Engineering_for_ImageNet.ipynb)
and the [ImageNet class index](https://s3.amazonaws.com/deep-learning-models/image-models/imagenet_class_index.json)
to map training labels to prompts through WordNet IDs.

Dataset files, third-party repository snapshots, papers, and pretrained weights
are not distributed in this source release.

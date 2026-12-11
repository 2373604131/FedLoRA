# Attribution and upstream references

This project originated from [AshwinRJ/Federated-Learning-PyTorch](https://github.com/AshwinRJ/Federated-Learning-PyTorch).
The original MIT license and copyright notice are retained in `LICENSE`.

The CLIP dependency is installed separately from
[OpenAI CLIP](https://github.com/openai/CLIP), commit
`d05afc436d78f1c48dc0dbf8e5980a9d471f35f6`. Its code, model weights, and license
are maintained by that project and are not bundled here.

The baseline implementations follow these public method references, with the
adaptations described in `docs/protocol.md`:

- [LoRA-FAIR](https://github.com/jmbian/LoRA-FAIR), commit
  `6afb36c4d8ff9f7b5dce5fd4be7728d4f9467d5a`: server correction objective and defaults.
- [FedGraB](https://github.com/ZackZikaiXiao/FedGraB), revision `7394da67`:
  SGB/PID and BCE conventions. The training-frequency prior is an explicit
  adaptation in this repository.
- [FedPuReL](https://github.com/shihaohou/FedPuReL): temperature alignment and
  gradient purification, implemented here under the common global-model protocol.
- [LIFT](https://github.com/shijxcs/LIFT): local logit-adjustment baseline.
- [MonoSoup](https://github.com/alirezaabdollahpour/MonoSoup): Auto Effective-Rank
  deployment baseline.
- [Adaptive Federated Optimization](https://arxiv.org/abs/2003.00295): FedAdam.

Dataset files, third-party repository snapshots, papers, and pretrained weights
are not distributed in this source release.

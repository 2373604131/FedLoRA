"""Portable dataset/model setup without cluster or archived-result dependencies."""
import json
from pathlib import Path

import numpy as np
import torch
from torch.nn import functional as F

from .architecture import ARCH, BudgetCLIP
from .federated_moments import CAP, DRAWS, POOL
from .io import save_checkpoint, sha256, write_json
from .partition import make_split, partition_existing, participation
from .randomness import seed_all


MAIN_METHODS = ("FedAvg", "FFA-LoRA", "LoRA-FAIR", "Fed-GraB", "FedYoYo", "FedPuReL_GM")
METHODS = MAIN_METHODS + ("FedAdam", "Fed-LIFT")
PROTOCOL = dict(model="ViT-B/16", architecture=ARCH, rounds=100, clients=20,
                first_round_clients=20, later_round_clients=8, batch_size=32,
                local_epochs=1, momentum=.9, weight_decay=5e-4,
                calibration="MC + AG + SR", reference_draws=list(DRAWS), reference_per_client=CAP,
                reference_pool=POOL, reference_seed="1000 * draw + client_id",
                prompt="a photo of a {}.", precision="float32", tf32=False)


def training_transform():
    from torchvision import transforms as T
    return T.Compose([
        T.RandomResizedCrop(224, scale=(.08, 1.), interpolation=T.InterpolationMode.BICUBIC),
        T.RandomHorizontalFlip(), T.ToTensor(),
        T.Normalize((.48145466, .4578275, .40821073), (.26862954, .26130258, .27577711)),
    ])


class Experiment:
    def __init__(self, args, prepare=False):
        import clip
        from torchvision.datasets import CIFAR100
        from .places import PlacesList

        self.args = args
        self.data_seed = args.seed if args.data_seed is None else args.data_seed
        self.root = Path(args.output)
        self.root.mkdir(parents=True, exist_ok=True)
        self.device = torch.device(args.device)
        if self.device.type == "cuda" and not torch.cuda.is_available():
            raise RuntimeError("CUDA is unavailable. Install a CUDA PyTorch build or use --device cpu.")
        torch.set_num_threads(args.threads)
        torch.backends.cuda.matmul.allow_tf32 = False
        torch.backends.cudnn.allow_tf32 = False
        seed_all(args.seed)
        pretrained, self.preprocess = clip.load(
            "ViT-B/16", device=self.device, jit=False, download_root=args.model_cache)
        pretrained.float().eval().requires_grad_(False)
        transform = training_transform()
        if args.dataset == "cifar100":
            self.data = CIFAR100(args.data, train=True, download=args.download, transform=transform)
            self.reference_data = CIFAR100(args.data, train=True, download=False, transform=self.preprocess)
        else:
            if not args.train_list:
                raise ValueError("List-based datasets require --train-list.")
            classes = None
            if args.dataset == "imagenet":
                if not args.class_map:
                    raise ValueError("ImageNet-LT requires --class-map. Run python -m fedclip.assets imagenet first.")
                mapping = json.loads(Path(args.class_map).read_text(encoding="utf-8"))
                if [r["label"] for r in mapping] != list(range(1000)):
                    raise ValueError("Expected 1,000 ordered ImageNet-LT labels.")
                classes = [r["name"] for r in mapping]
            self.data = PlacesList(args.data, args.train_list, transform, classes)
            if args.dataset == "imagenet":
                if any(Path(p).parent.name != mapping[y]["wnid"] for p, y in self.data.samples):
                    raise ValueError("ImageNet-LT training labels do not match the CLIP synsets.")
            self.reference_data = PlacesList(args.data, args.train_list, self.preprocess, self.data.classes)
        self.classes = self.data.classes
        labels = np.asarray(self.data.targets)
        self.split_path = self.root / "split.json"
        self.initial_path = self.root / "initial.pt"
        expected = dict(protocol=PROTOCOL, dataset=args.dataset, seed=args.seed,
                        data_seed=self.data_seed, imbalance=args.imbalance if args.dataset == "cifar100" else None,
                        mode=args.mode, disable_deep_v=args.disable_deep_v,
                        concentration=args.concentration, classes=self.classes,
                        train_list_sha256=sha256(args.train_list) if args.dataset != "cifar100" else None,
                        torch=str(torch.__version__), numpy=str(np.__version__))
        self.config_path = self.root / "protocol.json"
        if self.config_path.exists():
            if json.loads(self.config_path.read_text(encoding="utf-8")) != expected:
                raise ValueError("Output protocol/environment differs. Use a separate --output directory.")
        elif not prepare:
            raise FileNotFoundError("Run the prepare command for this --output directory first.")
        if self.split_path.exists():
            self.split = json.loads(self.split_path.read_text(encoding="utf-8"))
        elif prepare:
            self.split = (make_split(labels, args.concentration, self.data_seed, args.imbalance)
                          if args.dataset == "cifar100" else partition_existing(labels, args.concentration, self.data_seed))
            self.split["participants"] = participation(args.seed)
            self.split["classes"] = self.classes
        else:
            raise FileNotFoundError(self.split_path)
        if (self.split["seed"] != self.data_seed or self.split["concentration"] != args.concentration
                or self.split["classes"] != self.classes):
            raise ValueError("Split does not match the requested protocol.")
        ids = np.concatenate([np.asarray(x, dtype=np.int64) for x in self.split["clients"]])
        if len(set(ids.tolist())) != len(ids) or set(ids.tolist()) != set(self.split["train_indices"]):
            raise ValueError("Client partitions overlap or do not cover the selected training indices.")
        np.testing.assert_array_equal(np.bincount(labels[ids], minlength=len(self.classes)), self.split["class_counts"])
        if args.dataset == "cifar100" and any(n != 500 for n in np.bincount(labels, minlength=100)):
            raise ValueError("Expected the official balanced CIFAR-100 training set before LT sampling.")
        if len(self.split["participants"]) != 100:
            raise ValueError("Expected the complete 100-round participation plan.")
        if self.split["participants"] != participation(args.seed):
            raise ValueError("Round participation plan differs from the training seed.")
        self.config = expected
        with torch.no_grad():
            prompts = [f'a photo of a {c.replace("_", " ").replace("/", " ")}.' for c in self.classes]
            step = 128 if len(prompts) > 365 else len(prompts)
            text = torch.cat([F.normalize(pretrained.encode_text(
                clip.tokenize(prompts[i:i + step]).to(self.device)).float(), dim=-1)
                for i in range(0, len(prompts), step)])
        seed_all(args.seed)
        self.model = BudgetCLIP(pretrained.visual, text, pretrained.logit_scale.exp().detach(), ARCH, 1)
        self.model.to(self.device).float()
        del pretrained
        generated = self.model.snapshot(cpu=True)
        if self.initial_path.exists():
            self.initial = torch.load(self.initial_path, map_location="cpu", weights_only=True)
            if generated.keys() != self.initial.keys() or not all(torch.equal(generated[k], self.initial[k]) for k in generated):
                raise ValueError("Saved initialization differs from the seeded model initialization.")
        elif prepare:
            self.initial = generated
        else:
            raise FileNotFoundError(self.initial_path)
        if prepare:
            if not self.split_path.exists():
                write_json(self.split_path, self.split)
            if not self.initial_path.exists():
                save_checkpoint(self.initial_path, self.initial)
            if not self.config_path.exists():
                write_json(self.config_path, expected)

    def signature(self, method):
        package = Path(__file__).parent
        return dict(protocol=self.config, method=method, split=sha256(self.split_path),
                    initial=sha256(self.initial_path),
                    source={p.name: sha256(p) for p in sorted(package.glob("*.py"))})

    def folder(self, method):
        path = self.root / method
        path.mkdir(parents=True, exist_ok=True)
        return path

    def test_dataset(self):
        if self.args.dataset == "cifar100":
            from torchvision.datasets import CIFAR100
            return CIFAR100(self.args.data, train=False, download=self.args.download, transform=self.preprocess)
        from .places import PlacesList
        if not self.args.test_list:
            raise ValueError("Evaluation on list-based datasets requires --test-list.")
        test = PlacesList(self.args.data, self.args.test_list, self.preprocess, self.classes)
        if self.args.dataset == "imagenet":
            mapping = json.loads(Path(self.args.class_map).read_text(encoding="utf-8"))
            if any(Path(p).parent.name != mapping[y]["wnid"] for p, y in test.samples):
                raise ValueError("ImageNet-LT test labels do not match the CLIP synsets.")
        return test

    def synchronize(self):
        if self.device.type == "cuda":
            torch.cuda.synchronize(self.device)

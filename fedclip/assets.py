"""Fetch only the public metadata or pinned augmentation dependency requested."""
import argparse
import ast
import hashlib
import json
import time
from http.client import HTTPException
from pathlib import Path, PurePosixPath
from urllib.request import Request, urlopen

YOYO_REV = "fc6d728febb461ca46eedd142ef835b6c6572f88"
YOYO_SHA = "435d05dfc548f1b4db59f35ab8fd85c2437ad4b985fdaf18cdfc9cb95c6e434f"
LIST_ROOT = "https://raw.githubusercontent.com/facebookresearch/classifier-balancing/main/data/ImageNet_LT/"
SOURCES = {
    "ImageNet_LT_train.txt": (LIST_ROOT + "ImageNet_LT_train.txt",
                             "efdbdad4f050237c310b2f354cf95a8b1d7c8d57a63c4ea4bb6bf2bcb012f37f"),
    "ImageNet_LT_test.txt": (LIST_ROOT + "ImageNet_LT_test.txt",
                            "d1590191cf8a71fada7b1aaedaa2d139a2aea93ff2f1b755319d0bd8dbaa55d5"),
    "clip.ipynb": ("https://raw.githubusercontent.com/openai/CLIP/main/notebooks/Prompt_Engineering_for_ImageNet.ipynb",
                   "1788d6598fedcea5ba835dbab218ba2e3c2384871d334ae773ccae53f265eade"),
    "index.json": ("https://s3.amazonaws.com/deep-learning-models/image-models/imagenet_class_index.json",
                   "a1e7a966a1f601d39e4b43e119b3e7dd4a2ad3ea08cf69847cbaf021013767bc"),
}


def verified(path, url, digest, *, download):
    if path.exists():
        data = path.read_bytes()
    elif download:
        for attempt in range(4):
            try:
                req = Request(url, headers={"User-Agent": "FedLoRA-reproduction"})
                with urlopen(req, timeout=45) as stream:
                    data = stream.read()
                break
            except (OSError, HTTPException) as exc:
                if attempt == 3:
                    raise RuntimeError(f"Could not download {url}. Place the file at {path} and rerun.") from exc
                time.sleep(2 ** attempt)
    else:
        raise FileNotFoundError(f"Missing {path}. See the asset preparation commands in README.md.")
    if digest not in (hashlib.sha256(data).hexdigest(), hashlib.sha256(data.replace(b"\r\n", b"\n")).hexdigest()):
        raise ValueError(f"Unexpected contents of {path.name}. Check the upstream revision.")
    if not path.exists():
        path.parent.mkdir(parents=True, exist_ok=True)
        tmp = path.with_suffix(path.suffix + ".partial")
        tmp.write_bytes(data)
        tmp.replace(path)
    return data


def yoyo_policy(directory, download=False):
    file = Path(directory) / "autoaug.py"
    url = f"https://raw.githubusercontent.com/shanss132/FedYoYo/{YOYO_REV}/data_loader/autoaug.py"
    verified(file, url, YOYO_SHA, download=download)
    return file


def class_mapping(train_lines, notebook, class_index):
    """Resolve LT labels through WordNet IDs. Never execute notebook cells."""
    names = None
    for cell in notebook["cells"]:
        source = "".join(cell.get("source", []))
        if cell["cell_type"] != "code" or "imagenet_classes =" not in source:
            continue
        for node in ast.parse(source).body:
            if isinstance(node, ast.Assign) and any(isinstance(t, ast.Name) and t.id == "imagenet_classes"
                                                   for t in node.targets):
                names = ast.literal_eval(node.value)
    if names is None or len(names) != 1000 or not all(isinstance(s, str) and s.strip() for s in names):
        raise ValueError("Cannot recover the 1,000 CLIP class prompts.")
    ids = {pair[0]: int(k) for k, pair in class_index.items()}
    by_label = {}
    for line in train_lines:
        path, label = line.rsplit(maxsplit=1)
        wnid = PurePosixPath(path).parent.name
        if by_label.setdefault(int(label), wnid) != wnid:
            raise ValueError("Inconsistent synset for a training label.")
    if sorted(by_label) != list(range(1000)) or set(by_label.values()) != set(ids):
        raise ValueError("Expected a one-to-one mapping to all ImageNet classes.")
    return [dict(label=i, wnid=w, clip_imagenet_index=ids[w], name=names[ids[w]])
            for i, w in sorted(by_label.items())]


def imagenet_metadata(directory):
    directory = Path(directory)
    files = {key: verified(directory / key, url, digest, download=True)
             for key, (url, digest) in SOURCES.items()}
    rows = class_mapping(files["ImageNet_LT_train.txt"].decode().splitlines(),
                         json.loads(files["clip.ipynb"]), json.loads(files["index.json"]))
    path = directory / "clip_classes.json"
    if path.exists() and json.loads(path.read_text(encoding="utf-8")) != rows:
        raise ValueError("Existing class names differ from the CLIP mapping.")
    path.write_text(json.dumps(rows, indent=2, ensure_ascii=False), encoding="utf-8")
    return path


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("asset", choices=("imagenet", "fedyoyo"))
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    if args.asset == "imagenet":
        print(imagenet_metadata(args.output or "data/imagenet"))
    else:
        print(yoyo_policy(args.output or "cache/fedyoyo", download=True))


if __name__ == "__main__":
    main()

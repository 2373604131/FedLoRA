"""Reader for the public Places-LT image lists."""
from pathlib import Path
from PIL import Image
from torch.utils.data import Dataset


class PlacesList(Dataset):
    def __init__(self, root, listing, transform, classes=None):
        self.root, self.transform = Path(root), transform
        self.samples = [(line.rsplit(maxsplit=1)[0], int(line.rsplit(maxsplit=1)[1]))
                        for line in Path(listing).read_text().splitlines() if line.strip()]
        self.targets = [label for _, label in self.samples]
        self.classes = classes
        if classes is None:
            names = {}
            for path, label in self.samples:
                parts = Path(path).parts[:-1]
                letter = next(i for i, part in enumerate(parts) if len(part) == 1 and part.isalpha())
                names[label] = ' '.join(parts[letter + 1:]).replace('_', ' ')
            self.classes = [names[i] for i in range(max(self.targets) + 1)]

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, index):
        relative, label = self.samples[index]
        with Image.open(self.root / relative.lstrip('/')) as image:
            return self.transform(image.convert('RGB')), label

import torch
from torch.utils.data import Dataset, DataLoader
from torchvision import transforms
from PIL import Image, UnidentifiedImageError
from pathlib import Path
from typing import List, Dict, Tuple, Optional, Callable


def _parse_flickr8k_tokens(token_file_path: Path) -> Dict[str, List[str]]:
    """
    Parses the Flickr8k.token.txt file to create a mapping of images to their captions.
    Time Complexity: O(N) where N is the number of lines in the token file.
    """
    if not token_file_path.exists():
        raise FileNotFoundError(f"Token file not found at: {token_file_path}")

    caption_mapping = {}
    with open(token_file_path, 'r', encoding='utf-8') as file:
        for line in file:
            # Lines are formatted as: image_name.jpg#0\tCaption text here.
            line = line.strip()
            if not line:
                continue

            try:
                # Split cleanly on the tab character
                identifier_part, caption_text = line.split('\t', 1)
                image_filename = identifier_part.split('#')[0]

                if image_filename not in caption_mapping:
                    caption_mapping[image_filename] = []
                caption_mapping[image_filename].append(caption_text)
            except ValueError:
                print(f"Skipping malformed line: {line}")
                continue

    return caption_mapping


def _load_split_filenames(split_file_path: Path) -> List[str]:
    """Reads a split file (e.g., trainImages.txt) and returns a list of filenames."""
    if not split_file_path.exists():
        raise FileNotFoundError(f"Split file not found at: {split_file_path}")

    with open(split_file_path, 'r', encoding='utf-8') as file:
        return [line.strip() for line in file if line.strip()]


class FlattenedFlickr8kDataset(Dataset):
    """
    A PyTorch Dataset that flattens a 1-to-N image-caption mapping into 1-to-1 pairs.
    If an image has 5 captions, it yields 5 distinct samples: (img, cap1), (img, cap2), etc.
    """
    def __init__(
        self,
        image_dir: Path,
        split_filenames: List[str],
        caption_mapping: Dict[str, List[str]],
        transform: Optional[Callable] = None
    ):
        self.image_dir = image_dir
        self.transform = transform

        # Unroll the dataset: Create a flat list of (filename, single_caption) tuples
        self.flat_samples: List[Tuple[str, str]] = []

        for fname in split_filenames:
            if fname in caption_mapping:
                for caption in caption_mapping[fname]:
                    self.flat_samples.append((fname, caption))

    def __len__(self) -> int:
        """Returns the fully expanded number of samples (e.g., 6000 images * 5 = 30000)."""
        return len(self.flat_samples)

    def __getitem__(self, index: int) -> Tuple[torch.Tensor, str]:
        """
        Retrieves a single image and its specifically paired single caption.
        """
        image_filename, single_caption = self.flat_samples[index]
        image_path = self.image_dir / image_filename

        try:
            image = Image.open(image_path).convert("RGB")
        except (FileNotFoundError, UnidentifiedImageError) as e:
            raise RuntimeError(f"Failed to load image at {image_path}. Error: {e}")

        if self.transform is not None:
            image = self.transform(image)

        return image, single_caption


def create_augmented_dataloaders(
    image_dir_path: str,
    text_dir_path: str,
    batch_size: int = 32,
    num_workers: int = 2
) -> Dict[str, DataLoader]:
    """
    Constructs DataLoaders using the flattened dataset and applies
    visual augmentations strictly to the training split.
    """
    image_dir = Path(image_dir_path)
    text_dir = Path(text_dir_path)

    # Define paths
    token_file = text_dir / "Flickr8k.token.txt"
    train_split_file = text_dir / "Flickr_8k.trainImages.txt"
    val_split_file = text_dir / "Flickr_8k.devImages.txt"
    test_split_file = text_dir / "Flickr_8k.testImages.txt"

    # Parse mappings (Assuming _parse_flickr8k_tokens and _load_split_filenames exist from previous steps)
    caption_mapping = _parse_flickr8k_tokens(token_file)
    train_filenames = _load_split_filenames(train_split_file)
    val_filenames = _load_split_filenames(val_split_file)
    test_filenames = _load_split_filenames(test_split_file)

    # Training Transform: Applies geometric and color space augmentations
    train_transform = transforms.Compose([
        transforms.Resize((256, 256)),               # Scale up slightly
        transforms.RandomCrop((224, 224)),           # Extract a random 224x224 patch
        transforms.RandomHorizontalFlip(p=0.5),      # 50% chance to mirror horizontally
        transforms.ColorJitter(brightness=0.2, contrast=0.2, saturation=0.2, hue=0.05), # Color shift
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
    ])

    # Evaluation Transform: Strictly deterministic scaling and centering
    eval_transform = transforms.Compose([
        transforms.Resize((256, 256)),
        transforms.CenterCrop((224, 224)),           # Always take the exact center
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
    ])

    train_dataset = FlattenedFlickr8kDataset(image_dir, train_filenames, caption_mapping, train_transform)
    val_dataset = FlattenedFlickr8kDataset(image_dir, val_filenames, caption_mapping, eval_transform)
    test_dataset = FlattenedFlickr8kDataset(image_dir, test_filenames, caption_mapping, eval_transform)

    return {
        'train': DataLoader(train_dataset, batch_size=batch_size, shuffle=True, num_workers=num_workers, drop_last=True),
        'val': DataLoader(val_dataset, batch_size=batch_size, shuffle=False, num_workers=num_workers),
        'test': DataLoader(test_dataset, batch_size=batch_size, shuffle=False, num_workers=num_workers)
    }
# PyTorch wrapper around the windows saved by data.py

import numpy as np
import torch
from torch.utils.data import Dataset
from tiles import NUM_CLASSES


class MarioDataset(Dataset):
    """Gives (onehot, ids) pairs.
    onehot is an (8, 14, 28) float array, the encoder input.
    ids is a (14, 28) long array, the cross entropy target.
    """

    def __init__(self, npz_path, split):
        d = np.load(npz_path)
        self.ids = torch.from_numpy(d[f"{split}_x"]).long()
        self.level = d[f"{split}_level"]
        self.col = d[f"{split}_col"]

    def __len__(self):
        return len(self.ids)

    def __getitem__(self, i):
        ids = self.ids[i]
        onehot = torch.nn.functional.one_hot(ids, NUM_CLASSES).permute(2, 0, 1).float()
        return onehot, ids

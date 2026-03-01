"""
SPMotif Dataset
- Wraps the PGIB InMemoryDataset into per-split Dataset classes
  with the same attributes as ColoredMNIST, Waterbirds, etc.
"""

import numpy as np
import torch
from torch.utils.data import Dataset
from torch_geometric.loader import DataLoader as PyGDataLoader

from PGIB.load_dataset import SPMotifDataset


class SPMotif(Dataset):
    """
    SPMotif dataset for a single split (train / val / test).

    Each sample is a PyG ``Data`` object (with ``x``, ``edge_index``, ``y``).
    ``__getitem__`` returns the ``Data`` object directly, so use
    ``torch_geometric.loader.DataLoader`` to batch correctly.

    Attributes that mirror the other dataset classes in this repo:
        targets, targets_all, n_classes, n_groups, group_array, group_labels
    """

    def __init__(self, root='PGIB/datasets', name='SPMotif',
                 split='train', transform=None, args=None):
        super().__init__()
        self.split = split
        self.transform = transform
        self.args = args

        split_map = {'train': 0, 'val': 1, 'test': 2}
        assert split in split_map, f"split must be one of {list(split_map.keys())}"

        # Load the full InMemoryDataset and select indices for this split
        full_dataset = SPMotifDataset(root, name)
        split_idx = split_map[split]
        indices = torch.where(full_dataset.split_indices == split_idx)[0].tolist()

        # Materialise the Data objects for this split
        self.data_list = [full_dataset[i] for i in indices]

        # --- labels --------------------------------------------------------
        y_array = np.array([int(d.y) for d in self.data_list])
        self.targets = torch.LongTensor(y_array)

        self.n_classes = len(np.unique(y_array))

        # Spurious attribute: base graph type (0=tree, 1=ladder, 2=wheel)
        spurious_array = np.array([int(d.spurious) for d in self.data_list])
        n_spurious = len(np.unique(spurious_array))

        self.targets_all = {
            'target': y_array.copy(),
            'sub_target': y_array.copy(),
            'spurious': spurious_array,
        }

        # Group index: flat index over (target, spurious) pairs
        # n_classes targets x n_spurious base graph types
        self.n_groups = self.n_classes * n_spurious
        target_spurious_to_group_ix = np.arange(self.n_groups).reshape(
            (self.n_classes, n_spurious)).astype('int')

        group_array = np.array([
            target_spurious_to_group_ix[y_array[i]][spurious_array[i]]
            for i in range(len(y_array))
        ])
        self.group_array = torch.LongTensor(group_array)
        self.targets_all['group_idx'] = group_array

        self.group_labels = [
            str((t, s))
            for t in range(self.n_classes)
            for s in range(n_spurious)
        ]
        self.spurious_group_names = ['tree', 'ladder', 'wheel']

    # ---- PyTorch Dataset interface ----------------------------------------

    def __len__(self):
        return len(self.data_list)

    def __getitem__(self, idx):
        data = self.data_list[idx]
        if self.transform is not None:
            data = self.transform(data)
        return data


def load_spmotif(args, train_shuffle=True, transform=None):
    """
    Default dataloader setup for SPMotif.

    Returns
    -------
    train_loader, val_loader, test_loader
        ``torch_geometric.loader.DataLoader`` instances.
    """
    train_set = SPMotif(split='train', transform=transform, args=args)
    val_set   = SPMotif(split='val',   transform=transform, args=args)
    test_set  = SPMotif(split='test',  transform=transform, args=args)

    train_loader = PyGDataLoader(train_set, batch_size=args.bs_trn,
                                 shuffle=train_shuffle,
                                 num_workers=args.num_workers)
    val_loader   = PyGDataLoader(val_set, batch_size=args.bs_val,
                                 shuffle=False,
                                 num_workers=args.num_workers)
    test_loader  = PyGDataLoader(test_set, batch_size=args.bs_val,
                                 shuffle=False,
                                 num_workers=args.num_workers)

    args.num_classes = train_set.n_classes
    args.num_node_features = train_set.data_list[0].num_node_features
    return train_loader, val_loader, test_loader


def load_dataloaders(args, train_shuffle=True, transform=None):
    return load_spmotif(args, train_shuffle, transform)


def visualize_dataset(dataloader, num_datapoints, title, args, save,
                      save_id, ftype='png', target_type='target'):
    """
    Does not currently apply to SPMotif dataset.
    """
    return
import torch
import pandas as pd
import numpy as np
from typing import Union


def split_association(
    association: Union[pd.DataFrame, torch.Tensor],
    test_size: float = 0.2,
    seed: int = None
    ) -> tuple[torch.Tensor, torch.Tensor]:

    """ 
    Splits the drug-disease association matrix into training and testing sets.
    Args:
        association (Union[pd.DataFrame, torch.Tensor]): The drug-disease association matrix.
        test_size (float): The proportion of the dataset to include in the test split.
        seed (int): Random seed for reproducibility.
    Returns:
        tuple[torch.Tensor, torch.Tensor]: The training and testing association matrices.
    """

    if seed is not None:
        torch.manual_seed(seed)

    rng = np.random.RandomState(seed)
    df = pd.DataFrame(association.cpu().numpy())
    arr = df.values
    pos = np.argwhere(arr == 1)
    
 
    N = len(pos)
    perm = rng.permutation(N)
    cut = int((1 - test_size) * N)
    tr_idx, te_idx = perm[:cut], perm[cut:]

    train_arr = np.zeros_like(arr, dtype=arr.dtype)
    test_arr  = np.zeros_like(arr, dtype=arr.dtype)
    train_pos = pos[tr_idx]
    test_pos  = pos[te_idx]
    train_arr[train_pos[:,0], train_pos[:,1]] = 1
    test_arr [test_pos [:,0], test_pos [:,1]] = 1

    train_df = pd.DataFrame(train_arr, index=df.index, columns=df.columns)
    test_df  = pd.DataFrame(test_arr,  index=df.index, columns=df.columns)

    train_tensor = torch.from_numpy(train_df.values).to(association.dtype)
    test_tensor  = torch.from_numpy(test_df.values).to(association.dtype)

    return train_tensor, test_tensor
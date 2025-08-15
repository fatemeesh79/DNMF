from sklearn.preprocessing import MinMaxScaler
import pandas as pd
import torch
import os


def load_data(BASE_DIR: str = "./data/") -> tuple:

    """
    Load the drug-disease association matrix and similarity matrices.
    Args:
        BASE_DIR (str): Base directory where the data files are located.
    Returns:
        tuple: A tuple containing the association matrix (X), drug similarity matrix (S_drug),
               and disease similarity matrix (S_disease).
    """

    association = pd.read_csv(
        os.path.join(BASE_DIR, "Drug_Disease_Association.csv"), 
        header=0, index_col=0
        )
    association = association.apply(pd.to_numeric, errors='coerce').fillna(0)
    X = torch.tensor(association.values, dtype=torch.float32)

    drug_similarity = pd.read_csv(
        os.path.join(BASE_DIR, "dr_dr_sim.csv"), 
        header=0, index_col=0
        )
    drug_similarity = drug_similarity.apply(pd.to_numeric, errors='coerce').fillna(0)
    S_drug = torch.tensor(drug_similarity.values, dtype=torch.float32)

    disease_similarity = pd.read_csv(
        os.path.join(BASE_DIR, "dis_dis_sim.csv"), 
        header=0, index_col=0
        )

    disease_similarity = pd.DataFrame(
        MinMaxScaler().fit_transform(disease_similarity.values),
        index=disease_similarity.index,
        columns=disease_similarity.columns
        ).apply(pd.to_numeric, errors='coerce').fillna(0)

    S_disease = torch.tensor(disease_similarity.values, dtype=torch.float32)

    return X, S_drug , S_disease
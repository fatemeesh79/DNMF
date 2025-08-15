import torch
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.metrics import (
    roc_auc_score,
    average_precision_score,
)


class Evaluate:

    def __init__(
            self, 
            ground_truth: torch.Tensor, 
            predictions: torch.Tensor,
            S_drug: torch.Tensor,
            S_disease: torch.Tensor
            ):


        self.ground_truth = ground_truth
        self.predictions = predictions
        self.S_drug = S_drug
        self.S_disease = S_disease

    def RMSE(self) -> float:
        """
        Calculate Root Mean Squared Error between predictions and ground truth.
        Returns:
            float: RMSE value.
        """
        preds = self.predictions.float()
        truth = self.ground_truth.float()
        mse = torch.mean((preds - truth) ** 2)
        return torch.sqrt(mse).item()

    def AUC(self) -> float:
        """
        Calculate Area Under the ROC Curve (ROC AUC) for the predictions.
        Returns:
            float: ROC AUC value.
        """
        # flatten to 1d arrays
        y_true = self.ground_truth.detach().cpu().numpy().ravel()
        y_score = self.predictions.detach().cpu().numpy().ravel()
        return roc_auc_score(y_true, y_score)

    def AUPR(self) -> float:
        """
        Calculate Area Under the Precision-Recall Curve (AUPR) for the predictions.

        Returns:
            float: Average precision (area under PR curve).
        """
        y_true = self.ground_truth.detach().cpu().numpy().ravel()
        y_score = self.predictions.detach().cpu().numpy().ravel()
        return average_precision_score(y_true, y_score)

    def confusion(self):

        y_true = torch.as_tensor(self.ground_truth, dtype=torch.bool)
        y_pred = torch.as_tensor(self.predictions, dtype=torch.bool)

        tp = torch.sum(y_true  & y_pred ).item()
        tn = torch.sum(~y_true & ~y_pred).item()
        fp = torch.sum(~y_true &  y_pred ).item()
        fn = torch.sum( y_true & ~y_pred).item()

        recall        = tp / (tp + fn + 0.000001)
        accuracy      = (tp + tn) / (tp + tn + fp + fn + 0.000001)
        precision     = tp / (tp + fp + 0.000001)
        f1            = 2 * precision * recall / (precision + recall + 0.000001)

        return {'TP': tp, 'TN': tn, 'FP': fp, 'FN': fn , "recall": recall , "accuracy": accuracy , "precision": precision ,"f1": f1}

    def f1(self):

        y_true = torch.as_tensor(self.ground_truth, dtype=torch.bool)
        y_pred = torch.as_tensor(self.predictions, dtype=torch.bool)

        # ── confusion‑matrix components ──────────────────────────────────────────

        tp = torch.sum(y_true  & y_pred ).item()
        tn = torch.sum(~y_true & ~y_pred).item()
        fp = torch.sum(~y_true &  y_pred ).item()
        fn = torch.sum( y_true & ~y_pred).item()

        recall        = tp / (tp + fn + 0.000001)
        precision     = tp / (tp + fp + 0.000001)
        f1            = 2 * precision * recall / (precision + recall + 0.000001)
        return f1
    
    def f2(self):

        y_true = torch.as_tensor(self.ground_truth, dtype=torch.bool)
        y_pred = torch.as_tensor(self.predictions, dtype=torch.bool)

        # ── confusion‑matrix components ──────────────────────────────────────────

        tp = torch.sum(y_true  & y_pred ).item()
        tn = torch.sum(~y_true & ~y_pred).item()
        fp = torch.sum(~y_true &  y_pred ).item()
        fn = torch.sum( y_true & ~y_pred).item()

        recall        = tp / (tp + fn + 0.000001)
        precision     = tp / (tp + fp + 0.000001)
        f2          =  5 * ((precision*recall)/ (4*precision + recall))
        return f2


    
    # def analyze_false_positives(self, threshold: float = 0.5):
    #     """
    #     Analyze high-scoring false positives: predicted 1s where ground truth is 0.

    #     For each such (drug, disease) pair:
    #         - Compute average similarity of disease with other diseases the drug actually treats.
    #         - Compute average similarity of drug with other drugs that actually treat the disease.

    #     Args:
    #         threshold (float): Threshold above which a prediction is considered positive.

    #     Returns:
    #         List[Tuple[int, int, float, float]]: Each tuple contains:
    #             (drug_idx, disease_idx, avg_disease_similarity, avg_drug_similarity)
    #     """
    #     results = []

    #     # Get boolean masks for predicted positives and ground truth negatives
    #     pred_pos = self.predictions == 1
    #     truth_neg = self.ground_truth == 0

    #     false_positives = torch.logical_and(pred_pos, truth_neg)

    #     fp_indices = torch.nonzero(false_positives, as_tuple=False)

    #     bad_predictions, good_predictions = 0, 0

    #     for i, j in fp_indices:
    #         i, j = i.item(), j.item()

    #         # Diseases that drug i actually treats
    #         known_diseases = torch.nonzero(self.ground_truth[i] == 1, as_tuple=False).squeeze()
    #         if known_diseases.ndim == 0:
    #             known_diseases = known_diseases.unsqueeze(0)
    #         disease_sims = self.S_disease[j, known_diseases]
    #         avg_disease_sim = torch.mean(disease_sims).item() if disease_sims.numel() > 0 else float('nan')

    #         # Drugs that actually treat disease j
    #         known_drugs = torch.nonzero(self.ground_truth[:, j] == 1, as_tuple=False).squeeze()
    #         if known_drugs.ndim == 0:
    #             known_drugs = known_drugs.unsqueeze(0)
    #         drug_sims = self.S_drug[i, known_drugs]
    #         avg_drug_sim = torch.mean(drug_sims).item() if drug_sims.numel() > 0 else float('nan')

    #         if (avg_disease_sim > threshold) or (avg_drug_sim > threshold):
    #                 good_predictions += 1
    #         else:
    #             bad_predictions += 1

    #         results.append((i, j, avg_disease_sim, avg_drug_sim))

    #     try:
    #         score = good_predictions / (bad_predictions + good_predictions)
    #     except ZeroDivisionError:
    #         score = 0.0

    #     return score

    # def AUPR2(self):
    #     y_true = self.ground_truth.detach().cpu().numpy().ravel()
    #     y_score = self.predictions.detach().cpu().numpy().ravel()
    #     order = np.argsort(-y_score)
    #     y_true_sorted = y_true[order]
    #     TP = 0
    #     FP = 0
    #     P = y_true.sum()
    #     precision_points = []
    #     recall_points = []

    #     for i, label in enumerate(y_true_sorted, start=1):
    #         if label == 1:
    #             TP += 1
    #         else:
    #             FP += 1
    #         precision = TP / (TP + FP)
    #         recall = TP / P
    #         precision_points.append(precision)
    #         recall_points.append(recall)

    #     precision_points = [1.0] + precision_points
    #     recall_points = [0.0] + recall_points

    #     plt.step(recall_points, precision_points, where='post')
    #     plt.xlabel('Recall')
    #     plt.ylabel('Precision')
    #     plt.title('Precision–Recall Curve')
    #     plt.ylim([0.0, 1.0])
    #     plt.xlim([0.0, 1.0])
    #     plt.show()

    #     # 6. Compute AUPR via trapezoidal rule
    #     aupr = 0.0
    #     for i in range(1, len(recall_points)):
    #         delta_recall = recall_points[i] - recall_points[i-1]
    #         aupr += precision_points[i] * delta_recall

    #     print(f"AUPR = {aupr:.4f}")


    
    def evaluate(self, threshold: float = 0.5):
        """
        Evaluate the model's performance using various metrics.

        Args:
            threshold (float): Threshold for binarizing predictions.

        Returns:
            dict: Dictionary containing evaluation metrics.
        """
        metrics = {
            'RMSE': self.RMSE(),
            'AUC': self.AUC(),
            'AUPR': self.AUPR(),
            'Confusion Matrix': self.confusion(),
            "f1": self.f1(),
            "f2": self.f2()
            # 'False Positive Rate': self.analyze_false_positives(threshold)
        }
        return metrics
    
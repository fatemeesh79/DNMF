import torch
import torch.optim as optim
from torch.optim.lr_scheduler import CosineAnnealingLR
import matplotlib.pyplot as plt
from typing import Tuple
from auxiliaries import split_association, load_data
from model import DNMFAutoencoder
from evaluate import Evaluate
import numpy as np
from sklearn.metrics import roc_curve, auc, precision_recall_curve, average_precision_score
from sklearn.metrics import roc_curve,roc_auc_score

# Fetch data and split


class DNMFAutoencoderTrainer:
    """
    Trainer for DNMFAutoencoder: handles data splitting, training loop,
    early stopping, evaluation, plotting, and saving/loading models.
    """

    def __init__(
        self,
        ranks: list,
        lr: float = 0.001,
        opt : str = "Adam",
        epochs: int = 200,
        patience: int = 10,
        eta_min: float = 1e-6,
        device: torch.device = None,
        alpha: float = 0.7,
        beta: float = 1,
    ):
        # Device setup
        self.device = device or torch.device('cuda' if torch.cuda.is_available() else 'cpu')

        X, S_drug, S_disease = load_data()
        self.train_full, self.X_test = split_association(X, test_size=0.2, seed=42)
        self.X_train, self.X_val = split_association(self.train_full, test_size=0.1, seed=42)

        self.X = X
        self.S_drug =S_drug
        self.S_disease = S_disease

        # Initialize model, optimizer, scheduler
        self.model = DNMFAutoencoder(
            X = self.X, 
            ranks = ranks,
            Sdrug = S_drug,
            Sdisease = S_disease,
            alpha = alpha,
            beta = beta,
        ).to(self.device)


        opt = opt.lower()
        if opt == "adam":
            self.optimizer = optim.Adam(self.model.parameters(), lr=lr)
        elif opt == "adamw":
            self.optimizer = optim.AdamW(self.model.parameters(), lr=lr)
        elif opt == "adagrad":
            self.optimizer = optim.Adagrad(self.model.parameters(), lr=lr)
        elif opt == "rmsprop":
            self.optimizer = optim.RMSprop(self.model.parameters(), lr=lr)
        elif opt == "sgd":
            self.optimizer = optim.SGD(self.model.parameters(), lr=lr)
        else:
            raise ValueError(f"Unknown optimizer '{opt}'. Choose from "
                            f"['adam','adamw','adagrad','rmsprop','sgd'].")

        # self.optimizer = optim.Adam(self.model.parameters(), lr=lr)
        self.scheduler = CosineAnnealingLR(self.optimizer, T_max=epochs, eta_min=eta_min)
        

        # Training params
        self.epochs = epochs
        self.patience = patience
        self.loss_history = {'train': [], 'val': []}

    def train(self, mode: str = 'trainfull') -> None:

        data_map = {
            'whole': self.X,
            'train': self.X_train,
            'val':   self.X_val,
            'test':  self.X_test,
            'trainfull':self.train_full
            }

        X_data = data_map.get(mode.lower())
        if X_data is None:
            raise ValueError("Mode must be 'whole', 'train', 'val', 'test' or 'trainfull' ")
        
        """Runs the training loop with early stopping based on validation loss."""
        best_val = float('inf')
        no_improve = 0

        for epoch in range(1, self.epochs + 1):
            # Training step
            self.model.train()
            self.optimizer.zero_grad()
            X_hat = self.model(X_data)
            loss_train = self.model.loss_function(X_data, X_hat)
            loss_train.backward()
            self.optimizer.step()
            self.scheduler.step()

            # Validation step
            self.model.eval()
            with torch.no_grad():
                X_val_hat = self.model(self.X_val)
                loss_val = self.model.loss_function(self.X_val, X_val_hat)

            # Record losses
            self.loss_history['train'].append(loss_train.item())
            self.loss_history['val'].append(loss_val.item())

            # Early stopping check
            if loss_val < best_val:
                best_val = loss_val
                no_improve = 0
                self._save_best_model()
            else:
                no_improve += 1

            print(f"Epoch {epoch}/{self.epochs}",
                  f"Train Loss: {loss_train.item():.4f}",
                  f"Val   Loss: {loss_val.item():.4f}")

            if no_improve >= self.patience:
                print(f"Early stopping at epoch {epoch}")
                break

        # Restore best model weights
        self._load_best_model()

    def evaluate(self, mode: str = 'test') -> Tuple[torch.Tensor, torch.Tensor, float]:
        """
        Evaluate the model on train, val, or test set.
        Returns (X_hat, binary_X_hat, RMSE).
        """
        data_map = {
            'whole': self.X,
            'train': self.X_train,
            'val':   self.X_val,
            'test':  self.X_test
        }

        X_data = data_map.get(mode.lower())
        if X_data is None:
            raise ValueError("Mode must be 'whole', 'train', 'val', or 'test'")

        self.model.eval()
        with torch.no_grad():
            X_hat = self.model(X_data)
            binary_hat = (X_hat > torch.mean(X_hat)).float()
            evaluator = Evaluate(
                ground_truth=self.X,
                predictions=binary_hat,
                S_drug=self.S_drug,
                S_disease=self.S_disease
            )
            evaluatorr = Evaluate(
                ground_truth=self.X,
                predictions=X_hat,
                S_drug=self.S_drug,
                S_disease=self.S_disease
            )

            evaluations = evaluator.evaluate()
            evaluationss = evaluatorr.evaluate()
        
        

        return X_hat, binary_hat, evaluations , evaluationss

    def plot_losses(self) -> None:
        """Plot training and validation loss curves."""
        plt.figure(figsize=(8, 5))
        plt.plot(self.loss_history['train'], label='Train Loss')
        plt.plot(self.loss_history['val'],   label='Val Loss')
        plt.xlabel('Epoch')
        plt.ylabel('Loss')
        plt.title('Training vs Validation Loss')
        plt.legend()
        plt.show()

    def plot_comparison(self, X_true: torch.Tensor, X_hat: torch.Tensor) -> None:
        """Visualize the original vs reconstructed matrices side by side."""
        fig, axs = plt.subplots(1, 2, figsize=(12, 6))
        axs[0].imshow(X_true.cpu().numpy(), cmap='hot', interpolation='nearest')
        axs[0].set_title('Original')
        axs[1].imshow(X_hat.cpu().numpy(), cmap='hot', interpolation='nearest')
        axs[1].set_title('Reconstructed')
        plt.show()
    

    def plot_confusion_matrix(self, X_true: torch.Tensor, X_hat: torch.Tensor, plot="bar"):

        y_true = torch.as_tensor(X_true, dtype=torch.bool)
        y_pred = torch.as_tensor(X_hat, dtype=torch.bool)

        tp = torch.sum(y_true  & y_pred ).item()
        tn = torch.sum(~y_true & ~y_pred).item()
        fp = torch.sum(~y_true &  y_pred ).item()
        fn = torch.sum( y_true & ~y_pred).item()
        if plot is not None:
            plt.figure(figsize=(6, 5))
            if plot == "bar":
                labels = ["TP", "FP", "FN", "TN"]
                values = [tp, fp, fn, tn]
                colors = ["green", "red", "orange", "blue"]  # original palette
                bars = plt.bar(labels, values, color=colors)
                for bar, val in zip(bars, values):
                    plt.text(bar.get_x() + bar.get_width() / 2,bar.get_height() + 0.01 * max(values),f"{val:,}",ha="center", va="bottom", fontsize=10)

                plt.title("ConfusionMatrix Components")
                plt.ylabel("Count")

            elif plot == "heatmap":
                cm = np.array([[tp, fn], [fp, tn]])
                plt.imshow(cm, cmap="Blues")
                plt.title("Confusion Matrix")
                plt.xlabel("Predicted"); plt.ylabel("Actual")
                plt.xticks([0, 1], ["Positive", "Negative"])
                plt.yticks([0, 1], ["Positive", "Negative"])
                for i in range(2):
                    for j in range(2):
                        plt.text(j, i, f"{cm[i, j]:,}",ha="center", va="center",color="white" if cm[i, j] > cm.max()/2 else "black",fontsize=12)
                plt.colorbar(fraction=0.046, pad=0.04)

        plt.tight_layout()
        plt.show()



    
    def plot_AUPR_Curve(elf, X_true: torch.Tensor, X_hat: torch.Tensor):

        y_true = X_true.detach().cpu().numpy().ravel()
        y_pred = X_hat.detach().cpu().numpy().ravel()
        fpr, tpr, _ = roc_curve(y_true, y_pred)
        roc_auc = auc(fpr, tpr)

        precision, recall, _ = precision_recall_curve(y_true, y_pred)
        avg_prec  = average_precision_score(y_true, y_pred)
            
        # 4) Plot ROC
        plt.figure(figsize=(6,4))
        plt.plot(fpr, tpr, label=f'ROC (AUC={roc_auc:.2f})')
        plt.plot([0,1],[0,1], '--', label='Chance')
        plt.xlabel('False Positive Rate')
        plt.ylabel('True Positive Rate')
        plt.title('ROC Curve')
        plt.legend(loc='lower right')
        plt.tight_layout()
        
        # 5) Plot PR
        plt.figure(figsize=(6,4))
        plt.plot(recall, precision, label=f'PR (AP={avg_prec:.2f})')
        plt.xlabel('Recall')
        plt.ylabel('Precision')
        plt.title('Precision_Recall Curve')
        plt.legend(loc='lower left')
        plt.tight_layout()
        
        plt.show()


    def save_model(self, filepath: str) -> None:
        """Save the model state dict to a file for later loading."""
        torch.save(self.model.state_dict(), filepath)
        print(f"Model saved to {filepath}")

    def load_model(self, filepath: str) -> None:
        """Load the model state dict from a file."""
        state_dict = torch.load(filepath, map_location=self.device)
        self.model.load_state_dict(state_dict)
        print(f"Model loaded from {filepath}")

    def _save_best_model(self) -> None:
        """Internal: save current model state dict."""
        self._best_state = {k: v.cpu().clone() for k, v in self.model.state_dict().items()}

    def _load_best_model(self) -> None:
        """Internal: load the best saved state dict."""
        if hasattr(self, '_best_state'):
            self.model.load_state_dict(self._best_state)

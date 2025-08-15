import torch
import numpy as np
import torch.nn as nn
from typing import List
import warnings
from sklearn.exceptions import ConvergenceWarning
from NMF import NMF
from auxiliaries import normalized_laplacian
import math
 


class DNMFAutoencoder(nn.Module):

    def __init__(
            self,
            X: torch.Tensor, 
            ranks: List[int], 
            Sdrug: torch.tensor, 
            Sdisease: torch.tensor, 
            eps: float = 1e-8, 
            alpha: float = 0.2,
            beta: float = 0.5,
            ) -> None:
        
        super().__init__()
        self.X = X
        self.m, self.n = X.shape
        self.num_layers = len(ranks)
        self.ranks = ranks
        self.sigmoid = nn.Sigmoid()
        self.encoder_layers = nn.ModuleList()
        self.decoder_layers = nn.ModuleList()
        self.Sdrug = Sdrug
        self.Sdisease = Sdisease
        self.eps = eps
        self.alpha, self.beta = alpha, beta

        self.register_buffer("L_drug",    normalized_laplacian(Sdrug,   eps))
        self.register_buffer("L_disease", normalized_laplacian(Sdisease, eps))

        input_data = X
        for i,r in enumerate(ranks):
            rows, cols = input_data.shape
            use_nndsvda = r <= min(rows, cols)
            init = 'nndsvd' if use_nndsvda else "random"

            with warnings.catch_warnings():
                warnings.filterwarnings("ignore", category=ConvergenceWarning)
                with np.errstate(divide="ignore", invalid="ignore", over="ignore"):
                    
                    nmf = NMF(
                        rank=r,
                        n_iter=300,
                        tol=1e-5,
                        init_mode = init,
                        random_state=42,
                    )
                    W, H, errors = nmf.fit(input_data)
                    # print(errors[-1])

            input_dim = self.m if i == 0 else ranks[i-1]
            encoder_layer = nn.Linear(input_dim, r, bias=False)
            encoder_layer.weight.data.copy_(torch.as_tensor(W.T, dtype=torch.float32))
            self.encoder_layers.append(encoder_layer)
            input_data = H

        reversed_ranks = list(reversed(ranks))
        for i,r in enumerate(reversed_ranks):
            out_dim = self.m if i == (len(reversed_ranks)-1) else reversed_ranks[i+1]
            decoder_layer = nn.Linear(r, out_dim , bias=False)
            decoder_layer.weight.data.copy_(self.encoder_layers[-(i + 1)].weight.data.T)
            self.decoder_layers.append(decoder_layer)
        
        self.activation = nn.Sigmoid()
    
    def encode(self, X: torch.Tensor) -> List[torch.Tensor]:
        h = X
        encodings: List[torch.Tensor] = []
        for layer in self.encoder_layers:
            h = self.activation((layer.weight @ h)).clamp(min = 0)
            encodings.append(h)
        return encodings
    
    def decode(self, encs: List[torch.Tensor]) -> torch.Tensor:
        h = encs[-1] 
        for i, layer in enumerate(self.decoder_layers):
            if i < len(encs):
                h = h + encs[-(i + 1)]  # skip / residual connection
            h = self.activation((layer.weight @ h))
            h = h.clamp(min = 0)
        return h
    
    def forward(self, X: torch.Tensor) -> torch.Tensor: 
        self.encodings = self.encode(X)
        X_hat = self.decode(self.encodings)
        return X_hat
    


    def loss_function(self, X: torch.Tensor, X_hat: torch.Tensor) -> torch.Tensor:
       
     
        # --------------- graph regularization -------------------------
        W0 = self.encoder_layers[0].weight  
        W1 = self.decoder_layers[-1].weight
        drug_reg    = torch.trace(W0 @ self.L_drug @ W0.T) +  torch.trace(W1.T @ self.L_drug @ W1)

        disease_reg = sum(torch.trace(h @ self.L_disease @ h.T) for h in self.encodings)
        
        graph_loss  = (drug_reg   +   disease_reg)
        # print("graph loss is:", graph_loss)


        # ---------------layer-wise loss -----------------------------------------
        enc: torch.Tensor = torch.tensor(0.0, device=X.device)
        prev = X                    
        for h, layer in zip(self.encodings, self.encoder_layers):
            delta = h - (layer.weight @ prev)
            enc += delta.norm(p="fro")
            prev = h
        
        dec : torch.Tensor = torch.tensor(0.0, device=X.device)

        for j , layerr in enumerate(self.decoder_layers , start=1):
            if j < len(self.encodings):
                delta = self.encodings[-j-1] - (layerr.weight @ self.encodings[-j])
            else:
                delta = X_hat - (layerr.weight @ self.encodings[0])
            dec += delta.norm(p = "fro")
        layer_wise = (enc + dec) 
        # print("layerwise:", layer_wise)


        P = self.Sdrug @ X @ self.Sdisease
        kernel = P / P.max().clamp(min=self.eps)

        W = torch.zeros_like(X)
        W[X == 1] = self.alpha
        W[X == 0] = self.beta * kernel[X == 0] 
        # W[X == 0] =  (self.beta - kernel[X == 0]) * kernel[X == 0]
        # W[X == 0] =  (0.5 - kernel[X == 0]) * math.exp(kernel[X == 0])


        rec_loss = torch.sum(W * (X - X_hat)**2)
        # print("recloss is:", rec_loss)


        return  rec_loss + graph_loss + layer_wise 
    
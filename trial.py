from sklearn.model_selection import ParameterGrid
import numpy as np
from train import DNMFAutoencoderTrainer
import pandas as pd
from tqdm import tqdm
import random
from warnings import filterwarnings


filterwarnings("ignore")


parametergrid = ParameterGrid({
    'ranks': [[350,150],[450,250,50],[500, 400, 300, 200, 100],[500, 400, 300, 200],[500, 400, 300, 200, 100, 50]],
    # 'opt' : ['Adam', "AdamW" , "Adagrad" , "RMSprop", "SGD"],
    # 'lr' : [0.1,0.01,0.001,0.0001],
    "alpha": np.arange(0.1, 2 , 0.1).tolist(),
    "beta": np.arange(0.1, 2 , 0.1).tolist(),
    # "alpha": [0.1,0.2,0.3,0.4,0.5,0.6,0.7,0.8,0.9,1,1.1,1.2,1.3,1.4,1.5,1.6,1.7,1.8,1.9,2,2.2,2.5,2.8,3],
    # "beta" : [0.05,0.09,0.1,0.15,0.2,1.25,0.3,0.4,0.5,0.6,0.7,0.8,0.9,1,1.1,1.01,1.2,1.3,1.5,1.8,2,2.3,2.5,3],
    'b': np.arange(0 , 4, 0.3).tolist(),
    'c': np.arange(0 , 1.6 , 0.3).tolist(),
    'd': np.arange(0 , 4 , 0.4).tolist()
})

import os
grid = list(parametergrid)

csv_file = 'result8.csv'
write_header = not os.path.isfile(csv_file)

if __name__ == '__main__':

    # Example usage

    list_of_results = []

    for params in tqdm(random.sample(grid, 2000)):
        print("starting")
        print("parm", params , "is doing:")
        trainer = DNMFAutoencoderTrainer(**params)
        trainer.train()

        # Evaluate on validation set
        X_hat, X_bin, evaluations , evaluationss = trainer.evaluate('val')

        confusion_matrix = {}
        if 'Confusion Matrix' in evaluations:
            confusion_matrix = evaluations.pop('Confusion Matrix')

        # --- Extract AUC and AUPR from the second dict (evaluationss) ---
        auc_from_evalss = evaluationss.get('AUC')
        aupr_from_evalss = evaluationss.get('AUPR')

        # --- Now build the row data ---
        row_data = params.copy()

        # Add everything remaining in evaluations (first dict), except AUC/AUPR which we'll override
        # If 'AUC' or 'AUPR' were in evaluations, pop them out so they don't linger
        evaluations.pop('AUC', None)
        evaluations.pop('AUPR', None)
        row_data.update(evaluations)

        # Override/add AUC and AUPR from the second dict
        row_data['AUC'] = auc_from_evalss
        row_data['AUPR'] = aupr_from_evalss

        # Add confusion-matrix fields (from the first dict)
        if confusion_matrix:
            row_data.update(confusion_matrix)

        # Convert to DataFrame and append to CSV
        row_df = pd.DataFrame([row_data])
        row_df.to_csv(
            csv_file,
            mode='a',                # append
            header=write_header,     # only write header once
            index=False
        )
        write_header = False
        print(f"Appended to {csv_file}: {row_data}")



        # confusion_matrix = evaluationss.pop('Confusion Matrix')
        # params.update(evaluationss)
        # params.update(confusion_matrix)

        # row_df = pd.DataFrame([params])
        # row_df.to_csv(csv_file,
        #               mode='a',               # append
        #               header=write_header,    # only write header once
        #               index=False)
        # write_header = False  
        # print(f"Appended to {csv_file}:", params)



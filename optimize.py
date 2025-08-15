import optuna
from train import DNMFAutoencoderTrainer
import os


def objective(trial):

    ranks = [500, 400, 300, 200, 100]
    # ranks = [512, 425, 375, 256, 128, 64]

    alpha = trial.suggest_float('alpha', 0.1 , 5 , step = 0.1)
    beta = trial.suggest_float('beta', 0.1, 5 , step = 0.1)  
    # a = trial.suggest_float('a', 5 , 7.5, step = 0.5)
    # b = trial.suggest_float('b', 0, 4.5 , step = 0.5) 
    # c = trial.suggest_float('c',  0, 2 , step = 0.4)
    # d = trial.suggest_float('d', 0, 2.4 ,step = 0.3)
    # opt = trial.suggest_categorical('opt', ['Adam', "AdamW" , "Adagrad" , "RMSprop", "SGD"])
    # lr = trial.suggest_categorical('lr', [0.1,0.01,0.001,0.0001])

 

    trainer = DNMFAutoencoderTrainer(
        ranks=ranks,
        opt = "Adam",
        lr = 0.001, 
        alpha=alpha,
        beta=beta,
        a = 0,
        b=1,
        c=1,
        d=1
        )
    
    trainer.train()
    X_hat, X_bin, evaluations, evaluationss = trainer.evaluate('val')
    score = evaluationss[metric_to_optimize]

    return score


if __name__ == "__main__":

    metric_to_optimize = "f1"  # Change this to the metric you want to optimize

    study = optuna.create_study(
        direction="maximize",  # Change to "minimize" if you want to minimize the objective.
        storage="sqlite:///db.sqlite3",  # Specify the storage URL here.
        study_name=metric_to_optimize.replace(' ', '_'),  # Unique name for the study.
        load_if_exists=True,  # Load the study if it already exists.
        )
    
    study.optimize(objective, n_trials= 300)

    print("Best trial:")
    trial = study.best_trial

    print(f"  Value: {trial.value}")
    print("  Params:")
    for key, value in trial.params.items():
        print(f"    {key}: {value}")


    
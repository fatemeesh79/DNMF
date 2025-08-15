from train import DNMFAutoencoderTrainer
import json


if __name__ == '__main__':
    ranks = [500,400,300,200,100,50]

    trainer = DNMFAutoencoderTrainer(
        ranks=ranks,
        lr = 0.001,
        epochs = 200,
        patience= 10,
        eta_min= 1e-6,
        device=None,
        alpha= 0.5,
        beta= 0.1,
        opt= "Adam"
        )
    
    trainer.train('trainfull')

    # Evaluate on test set
    X_hat, X_bin, evaluations , evaluationss = trainer.evaluate('test')
    
    print(f"Evaluation Metrics:")
    print(json.dumps(evaluations, indent=4))
    print(f"Evaluation Metrics not binary:")
    print(json.dumps(evaluationss, indent=4))
    # Plot training history and comparison
    trainer.plot_losses()
    trainer.plot_comparison(trainer.X, X_bin)

    trainer.plot_confusion_matrix(trainer.X, X_bin, plot="bar")
    trainer.plot_confusion_matrix(trainer.X, X_bin, plot= "heatmap")

    # trainer.plot_AUC_Curve(trainer.X, X_bin)
    # trainer.plot_AUPR_Curve(trainer.X, X_bin)

    trainer.plot_AUPR_Curve(trainer.X, X_hat)

    # Save and reload model
    trainer.save_model('dnmf_autoencoder.pth')
    # To load later:
    # trainer.load_model('dnmf_autoencoder.pth')



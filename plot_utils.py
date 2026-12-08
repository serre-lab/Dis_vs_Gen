import pickle

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt


METRICS = [
    ("p_x_loss", "Loss Magnitude", "P(x) Loss"),
    ("p_y_given_x_loss", "Loss Magnitude", "Classification Loss"),
    ("fid", "FID Score", "FID Score"),
    ("acc", "Accuracy", "Validation Accuracy"),
]


def plot_losses(losses_arrays, save_dir):
    """Plot the logged training curves and pickle the raw values."""
    fig, axes = plt.subplots(2, 2, figsize=(14, 10))
    axes = axes.flatten()

    plot_index = 0
    for key, ylabel, title in METRICS:
        values = losses_arrays.get(key)
        if values:
            ax = axes[plot_index]
            ax.plot(range(len(values)), values, label=key)
            ax.set_xlabel("Evaluation step")
            ax.set_ylabel(ylabel)
            ax.set_title(title)
            ax.legend()
            plot_index += 1

    # remove unused subplots
    for i in range(plot_index, len(axes)):
        fig.delaxes(axes[i])

    plt.tight_layout()
    plt.savefig(f"{save_dir}/training_curves.png")
    plt.close(fig)

    with open(f"{save_dir}/losses_arrays.pkl", "wb") as pickle_file:
        pickle.dump(losses_arrays, pickle_file)

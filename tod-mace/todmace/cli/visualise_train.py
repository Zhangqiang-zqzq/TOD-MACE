import os
import matplotlib.pyplot as plt
import numpy as np
import torch
from todmace.tools import torch_geometric


class TrainingPlotter:
    def __init__(self, dataloader, filename: str, plot_frequency: int = 1):
        self.dataloader = dataloader
        self.filename = filename
        self.plot_frequency = plot_frequency

    def plot(self, epoch: int, model: torch.nn.Module, rank: int = 0):
        if rank != 0:
            return

        model.eval()
        device = next(model.parameters()).device

        ref_detaE = []
        pred_detaE = []
        with torch.no_grad():
            for batch in self.dataloader:
                batch = batch.to(device)
                output = model(
                    batch.to_dict(),
                    training=False,
                    compute_force=False,
                    compute_virials=False,
                    compute_stress=False,
                )

                if batch.energy is not None and output.get("energy") is not None:
                    ref_detaE.extend(batch.energy.cpu().numpy())
                    pred_detaE.extend(output["energy"].cpu().numpy())

        if len(ref_detaE) == 0:
            return

        ref_detaE = np.array(ref_detaE)
        pred_detaE = np.array(pred_detaE)

        rmse = np.sqrt(np.mean((ref_detaE - pred_detaE) ** 2))
        mae = np.mean(np.abs(ref_detaE - pred_detaE))

        plt.figure(figsize=(7, 6))

        plt.scatter(ref_detaE, pred_detaE, alpha=0.6, color='#1f77b4', edgecolors='w', s=50)

        min_val = min(np.min(ref_detaE), np.min(pred_detaE))
        max_val = max(np.max(ref_detaE), np.max(pred_detaE))
        padding = (max_val - min_val) * 0.05
        plt.plot([min_val - padding, max_val + padding],
                 [min_val - padding, max_val + padding],
                 'k--', lw=2, label="Ideal Fit")

        plt.xlabel("Reference $\Delta E$ (kcal/mol)", fontsize=12, fontweight='bold')
        plt.ylabel("Predicted $\Delta E$ (kcal/mol)", fontsize=12, fontweight='bold')
        plt.title(
            f"Epoch {epoch} - EDA Interaction Energy Prediction\nRMSE: {rmse:.4f} kcal/mol | MAE: {mae:.4f} kcal/mol",
            fontsize=13, pad=15)

        plt.legend(loc="upper left")
        plt.grid(True, linestyle=':', alpha=0.7)

        os.makedirs(os.path.dirname(self.filename), exist_ok=True)
        plt.savefig(self.filename, bbox_inches='tight', dpi=300)
        plt.close()
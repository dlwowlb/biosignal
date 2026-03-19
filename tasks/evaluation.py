"""
Evaluation and Metrics for Disease Prediction Tasks.
Includes confusion matrix, classification report, and feature extraction for LLM.
"""
import numpy as np
import torch
from typing import Dict, List, Optional

import sys, os
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from models.foundation_model import BioSignalFoundationModel


class ModelEvaluator:
    """Comprehensive evaluation of the foundation model on disease prediction tasks."""

    def __init__(self, model: BioSignalFoundationModel, device: str = "cpu"):
        self.model = model.to(device)
        self.device = device

    @torch.no_grad()
    def predict(self, dataloader) -> Dict:
        """Run inference on a dataloader."""
        self.model.eval()
        all_preds, all_labels, all_probs, all_features = [], [], [], []

        for batch in dataloader:
            signals = batch["signal"].to(self.device)
            labels = batch.get("label")

            features = self.model.extract_features(signals)
            probs = features.get("probabilities")
            cls_feat = features["cls_features"]

            if probs is not None:
                preds = probs.argmax(dim=-1)
                all_preds.extend(preds.cpu().numpy())
                all_probs.extend(probs.cpu().numpy())

            if labels is not None:
                all_labels.extend(labels.numpy())

            all_features.extend(cls_feat.cpu().numpy())

        return {
            "predictions": np.array(all_preds) if all_preds else None,
            "labels": np.array(all_labels) if all_labels else None,
            "probabilities": np.array(all_probs) if all_probs else None,
            "features": np.array(all_features),
        }

    @staticmethod
    def confusion_matrix(labels: np.ndarray, predictions: np.ndarray, n_classes: int) -> np.ndarray:
        """Compute confusion matrix."""
        cm = np.zeros((n_classes, n_classes), dtype=int)
        for true, pred in zip(labels, predictions):
            cm[int(true)][int(pred)] += 1
        return cm

    @staticmethod
    def classification_report(
        labels: np.ndarray,
        predictions: np.ndarray,
        class_names: List[str],
    ) -> str:
        """Generate a text classification report."""
        n_classes = len(class_names)
        report_lines = []
        report_lines.append(f"{'Class':<20} {'Precision':>10} {'Recall':>10} {'F1':>10} {'Support':>10}")
        report_lines.append("-" * 60)

        total_support = 0
        weighted_f1 = 0

        for c in range(n_classes):
            tp = ((predictions == c) & (labels == c)).sum()
            fp = ((predictions == c) & (labels != c)).sum()
            fn = ((predictions != c) & (labels == c)).sum()

            precision = tp / max(tp + fp, 1)
            recall = tp / max(tp + fn, 1)
            f1 = 2 * precision * recall / max(precision + recall, 1e-8)
            support = (labels == c).sum()

            report_lines.append(
                f"{class_names[c]:<20} {precision:>10.4f} {recall:>10.4f} {f1:>10.4f} {support:>10d}"
            )

            total_support += support
            weighted_f1 += f1 * support

        report_lines.append("-" * 60)
        overall_acc = (predictions == labels).mean()
        weighted_f1 /= max(total_support, 1)
        report_lines.append(f"{'Overall Accuracy':<20} {overall_acc:>10.4f}")
        report_lines.append(f"{'Weighted F1':<20} {weighted_f1:>10.4f}")

        return "\n".join(report_lines)

    @staticmethod
    def format_confusion_matrix(cm: np.ndarray, class_names: List[str]) -> str:
        """Format confusion matrix as readable string."""
        header = f"{'':>12}" + "".join(f"{name:>10}" for name in class_names)
        lines = [header, "-" * (12 + 10 * len(class_names))]
        for i, name in enumerate(class_names):
            row = f"{name:>12}" + "".join(f"{cm[i][j]:>10d}" for j in range(len(class_names)))
            lines.append(row)
        return "\n".join(lines)

    def generate_evaluation_summary(
        self,
        results: Dict,
        class_names: List[str],
        task_name: str,
    ) -> Dict:
        """
        Generate comprehensive evaluation summary for LLM interpretation.
        This output is designed to be fed to the LLM for clinical interpretation.
        """
        labels = results["labels"]
        preds = results["predictions"]
        probs = results["probabilities"]
        features = results["features"]

        n_classes = len(class_names)
        cm = self.confusion_matrix(labels, preds, n_classes)
        report = self.classification_report(labels, preds, class_names)
        cm_str = self.format_confusion_matrix(cm, class_names)

        # Feature statistics
        feature_stats = {
            "mean_norm": float(np.linalg.norm(features, axis=1).mean()),
            "std_norm": float(np.linalg.norm(features, axis=1).std()),
            "feature_dim": features.shape[1],
        }

        # Confidence analysis
        max_probs = probs.max(axis=1)
        confidence_analysis = {
            "mean_confidence": float(max_probs.mean()),
            "min_confidence": float(max_probs.min()),
            "max_confidence": float(max_probs.max()),
            "low_confidence_ratio": float((max_probs < 0.5).mean()),
            "high_confidence_ratio": float((max_probs > 0.9).mean()),
        }

        # Per-class confidence
        per_class_confidence = {}
        for c in range(n_classes):
            mask = labels == c
            if mask.sum() > 0:
                per_class_confidence[class_names[c]] = {
                    "mean_confidence": float(max_probs[mask].mean()),
                    "accuracy": float((preds[mask] == c).mean()),
                    "n_samples": int(mask.sum()),
                }

        # Misclassification analysis
        misclassified = preds != labels
        misclass_info = []
        if misclassified.any():
            for idx in np.where(misclassified)[0][:10]:  # top 10
                misclass_info.append({
                    "true_class": class_names[int(labels[idx])],
                    "predicted_class": class_names[int(preds[idx])],
                    "confidence": float(max_probs[idx]),
                    "class_probabilities": {
                        class_names[c]: float(probs[idx][c]) for c in range(n_classes)
                    },
                })

        summary = {
            "task_name": task_name,
            "n_classes": n_classes,
            "class_names": class_names,
            "n_samples": len(labels),
            "overall_accuracy": float((preds == labels).mean()),
            "classification_report": report,
            "confusion_matrix": cm_str,
            "confusion_matrix_raw": cm.tolist(),
            "feature_statistics": feature_stats,
            "confidence_analysis": confidence_analysis,
            "per_class_analysis": per_class_confidence,
            "sample_misclassifications": misclass_info,
            "model_info": self.model.get_model_summary(),
        }

        return summary
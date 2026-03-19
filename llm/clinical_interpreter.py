"""
LLM Clinical Interpreter - Anthropic Claude Integration.

Uses the Foundation Model's predictions and extracted features to generate
comprehensive clinical interpretations via LLM.

Features:
- Clinical report generation from model outputs
- Multi-task interpretation (arrhythmia + HRV + apnea)
- Risk stratification
- Treatment recommendations
- Confidence-aware interpretations
"""
import json
from typing import Dict, Optional, List
import numpy as np


class ClinicalInterpreter:
    """
    LLM-powered clinical interpretation of biosignal analysis results.

    Integrates with Anthropic's Claude API to generate human-readable
    clinical reports from model predictions and features.
    """

    SYSTEM_PROMPT = """You are an expert clinical cardiology AI assistant. You analyze biosignal 
(ECG/PPG) model predictions and generate comprehensive clinical reports.

Your reports should include:
1. **Executive Summary**: Key findings in 2-3 sentences
2. **Detailed Findings**: Analysis of each detected condition with confidence levels
3. **Risk Assessment**: Overall cardiovascular risk based on combined signals
4. **Clinical Significance**: What these findings mean for patient care
5. **Recommended Actions**: Suggested follow-up tests, monitoring, or specialist referrals
6. **Limitations**: Model confidence and any caveats about AI-based interpretation

Use proper medical terminology. Note that these are AI-assisted interpretations 
and should be confirmed by a qualified cardiologist. Always err on the side of caution 
for borderline findings."""

    TASK_PROMPTS = {
        "arrhythmia": """Analyze the following arrhythmia detection results from a 12-lead ECG analysis:

**Model Prediction Results:**
{results}

**Feature Statistics:**
{features}

**Confidence Analysis:**
{confidence}

Please provide a clinical interpretation focusing on:
- The detected arrhythmia type and its clinical significance
- Whether the confidence level supports clinical action
- Differential diagnoses to consider
- Urgency of follow-up (routine vs urgent)
- Recommended additional tests (Holter, EP study, etc.)""",

        "afib": """Analyze the following Atrial Fibrillation screening results:

**Model Prediction Results:**
{results}

**Risk Factors:**
{features}

**Confidence Analysis:**
{confidence}

Please provide a clinical interpretation focusing on:
- AF detection confidence and type (paroxysmal vs persistent if determinable)
- CHA₂DS₂-VASc score implications
- Stroke risk assessment
- Anticoagulation therapy considerations
- Heart rate control vs rhythm control discussion""",

        "heart_failure": """Analyze the following Heart Failure assessment from combined ECG and PPG signals:

**Model Prediction Results:**
{results}

**Signal Features:**
{features}

**Confidence Analysis:**
{confidence}

Please provide a clinical interpretation focusing on:
- HFrEF vs HFpEF differentiation and clinical implications
- NYHA functional class estimation
- Recommended cardiac imaging (Echo, CMR)
- Biomarker testing (BNP/NT-proBNP)
- Initial management recommendations""",

        "sleep_apnea": """Analyze the following Sleep Apnea detection from PPG signals:

**Model Prediction Results:**
{results}

**PPG Features:**
{features}

**Confidence Analysis:**
{confidence}

Please provide a clinical interpretation focusing on:
- Apnea type (Obstructive vs Central) and severity estimation
- Impact on cardiovascular health
- Recommendation for polysomnography
- CPAP/BiPAP therapy considerations
- Associated comorbidity screening""",

        "multi_task": """Analyze the following comprehensive biosignal assessment with multiple simultaneous findings:

**Combined Model Results:**
{results}

**Cross-modal Features:**
{features}

**Per-task Confidence:**
{confidence}

Please provide a comprehensive clinical interpretation that:
- Synthesizes findings across all detected conditions
- Identifies potential interactions between conditions
- Prioritizes findings by clinical urgency
- Creates an integrated care plan
- Identifies highest-risk scenarios"""
    }

    def __init__(self, config=None):
        self.config = config
        self.model_name = config.model if config else "claude-sonnet-4-20250514"
        self.max_tokens = config.max_tokens if config else 2048
        self.temperature = config.temperature if config else 0.3

    def prepare_prompt(self, evaluation_summary: Dict, task_name: str = None) -> str:
        """
        Convert model evaluation results into a structured prompt for the LLM.
        """
        task = task_name or evaluation_summary.get("task_name", "arrhythmia")

        # Format results
        results_str = self._format_results(evaluation_summary)
        features_str = self._format_features(evaluation_summary)
        confidence_str = self._format_confidence(evaluation_summary)

        # Get task-specific prompt
        prompt_template = self.TASK_PROMPTS.get(task, self.TASK_PROMPTS["arrhythmia"])
        prompt = prompt_template.format(
            results=results_str,
            features=features_str,
            confidence=confidence_str,
        )

        return prompt

    def _format_results(self, summary: Dict) -> str:
        """Format prediction results for the prompt."""
        lines = []
        lines.append(f"Task: {summary['task_name']}")
        lines.append(f"Overall Accuracy: {summary['overall_accuracy']:.1%}")
        lines.append(f"Number of Samples: {summary['n_samples']}")
        lines.append(f"\nClassification Report:\n{summary['classification_report']}")
        lines.append(f"\nConfusion Matrix:\n{summary['confusion_matrix']}")

        # Per-class analysis
        lines.append("\nPer-Class Analysis:")
        for class_name, info in summary.get("per_class_analysis", {}).items():
            lines.append(
                f"  {class_name}: Accuracy={info['accuracy']:.1%}, "
                f"Confidence={info['mean_confidence']:.3f}, "
                f"N={info['n_samples']}"
            )

        return "\n".join(lines)

    def _format_features(self, summary: Dict) -> str:
        """Format feature statistics for the prompt."""
        stats = summary.get("feature_statistics", {})
        model_info = summary.get("model_info", {})
        lines = [
            f"Feature Dimension: {stats.get('feature_dim', 'N/A')}",
            f"Mean Feature Norm: {stats.get('mean_norm', 'N/A'):.4f}",
            f"Model Parameters: {model_info.get('total_parameters', 'N/A'):,}",
            f"Embedding Dimension: {model_info.get('embed_dim', 'N/A')}",
            f"Transformer Layers: {model_info.get('n_layers', 'N/A')}",
        ]
        return "\n".join(lines)

    def _format_confidence(self, summary: Dict) -> str:
        """Format confidence analysis for the prompt."""
        conf = summary.get("confidence_analysis", {})
        lines = [
            f"Mean Confidence: {conf.get('mean_confidence', 0):.3f}",
            f"Min Confidence: {conf.get('min_confidence', 0):.3f}",
            f"Max Confidence: {conf.get('max_confidence', 0):.3f}",
            f"Low Confidence Ratio (<0.5): {conf.get('low_confidence_ratio', 0):.1%}",
            f"High Confidence Ratio (>0.9): {conf.get('high_confidence_ratio', 0):.1%}",
        ]

        # Sample misclassifications
        misclass = summary.get("sample_misclassifications", [])
        if misclass:
            lines.append("\nNotable Misclassifications:")
            for m in misclass[:5]:
                lines.append(
                    f"  True: {m['true_class']} → Predicted: {m['predicted_class']} "
                    f"(confidence: {m['confidence']:.3f})"
                )

        return "\n".join(lines)

    def generate_report_prompt(self, evaluation_summary: Dict) -> Dict:
        """
        Generate the full API request payload for clinical report generation.

        Returns a dict that can be used with the Anthropic API:
        {
            "model": "claude-sonnet-4-20250514",
            "max_tokens": 2048,
            "system": "...",
            "messages": [{"role": "user", "content": "..."}]
        }
        """
        prompt = self.prepare_prompt(evaluation_summary)

        return {
            "model": self.model_name,
            "max_tokens": self.max_tokens,
            "temperature": self.temperature,
            "system": self.SYSTEM_PROMPT,
            "messages": [
                {"role": "user", "content": prompt}
            ],
        }

    def generate_report_local(self, evaluation_summary: Dict) -> str:
        """
        Generate a clinical report WITHOUT calling the LLM API.
        Uses rule-based logic as a fallback / demonstration.
        """
        task = evaluation_summary.get("task_name", "unknown")
        accuracy = evaluation_summary.get("overall_accuracy", 0)
        class_names = evaluation_summary.get("class_names", [])
        confidence = evaluation_summary.get("confidence_analysis", {})
        per_class = evaluation_summary.get("per_class_analysis", {})

        report_lines = []
        report_lines.append("=" * 70)
        report_lines.append("CLINICAL INTERPRETATION REPORT")
        report_lines.append("BioSignal Foundation Model - AI-Assisted Analysis")
        report_lines.append("=" * 70)

        # Executive Summary
        report_lines.append("\n📋 EXECUTIVE SUMMARY")
        report_lines.append("-" * 40)

        mean_conf = confidence.get("mean_confidence", 0)
        if mean_conf > 0.85:
            conf_text = "HIGH confidence"
        elif mean_conf > 0.6:
            conf_text = "MODERATE confidence"
        else:
            conf_text = "LOW confidence (results should be interpreted with caution)"

        report_lines.append(
            f"Analysis completed for {task} detection task with {conf_text}. "
            f"Overall model accuracy: {accuracy:.1%}."
        )

        # Detailed findings per class
        report_lines.append("\n📊 DETAILED FINDINGS")
        report_lines.append("-" * 40)
        for class_name, info in per_class.items():
            acc = info.get("accuracy", 0)
            conf = info.get("mean_confidence", 0)
            n = info.get("n_samples", 0)
            status = "✅" if acc > 0.8 else "⚠️" if acc > 0.6 else "❌"
            report_lines.append(
                f"  {status} {class_name}: Detection accuracy {acc:.1%}, "
                f"Confidence {conf:.3f}, N={n}"
            )

        # Risk Assessment
        report_lines.append("\n🔴 RISK ASSESSMENT")
        report_lines.append("-" * 40)
        if task == "arrhythmia":
            report_lines.append(
                "  Arrhythmia detection requires clinical confirmation. "
                "High-confidence detections of AFib or AV Block warrant "
                "immediate cardiology consultation."
            )
        elif task == "sleep_apnea":
            report_lines.append(
                "  PPG-based apnea detection is screening-level. "
                "Positive findings should be confirmed with polysomnography."
            )

        # Recommendations
        report_lines.append("\n💊 RECOMMENDED ACTIONS")
        report_lines.append("-" * 40)
        low_conf_ratio = confidence.get("low_confidence_ratio", 0)
        if low_conf_ratio > 0.3:
            report_lines.append("  ⚠️  High proportion of low-confidence predictions.")
            report_lines.append("     Recommend manual review of borderline cases.")
        report_lines.append("  • Confirm findings with standard clinical assessment")
        report_lines.append("  • Consider 24-hour Holter monitoring for arrhythmia cases")
        report_lines.append("  • Schedule echocardiography if structural disease suspected")

        # Limitations
        report_lines.append("\n⚠️  LIMITATIONS")
        report_lines.append("-" * 40)
        report_lines.append(
            "  This is an AI-assisted interpretation and should NOT be used "
            "as the sole basis for clinical decision-making. All findings "
            "must be confirmed by a qualified healthcare professional."
        )

        report_lines.append("\n" + "=" * 70)
        return "\n".join(report_lines)

    def generate_api_call_code(self, evaluation_summary: Dict) -> str:
        """
        Generate Python code for calling the Anthropic API with the clinical prompt.
        User can copy this code and run it with their API key.
        """
        payload = self.generate_report_prompt(evaluation_summary)
        code = f'''
import anthropic

# Initialize client (set ANTHROPIC_API_KEY environment variable)
client = anthropic.Anthropic()

# Generate clinical report
response = client.messages.create(
    model="{payload['model']}",
    max_tokens={payload['max_tokens']},
    temperature={payload['temperature']},
    system="""{payload['system']}""",
    messages={json.dumps(payload['messages'], indent=4)}
)

# Print the clinical report
print(response.content[0].text)
'''
        return code

"""
ATS System — Evaluation Module
Precision, Recall, F1, Confusion Matrix, Threshold Sweep
"""

from dataclasses import dataclass
from ats_pipeline import screen_resume, threshold_sweep


# ─────────────────────────────────────────────
# LABELED DATASET (synthetic — replace with real)
# ─────────────────────────────────────────────

LABELED_DATASET = [
    # (resume_text, label)   label: 1 = should be selected, 0 = should be rejected
    ("Python developer 5 years machine learning TensorFlow PyTorch NLP AWS SageMaker SQL data pipelines MLOps model deployment deep learning BERT transformers", 1),
    ("Senior data scientist TensorFlow PyTorch NLP cloud GCP AWS Python SQL pipelines production models MLOps communication leadership", 1),
    ("Data scientist 4 years Python scikit-learn pandas NLP some TensorFlow AWS certified SQL dashboards stakeholder communication", 1),
    ("Machine learning engineer deep learning computer vision PyTorch NLP transformers GCP Kubeflow Python SQL Airflow data pipelines", 1),
    ("Python ML engineer 3 years TensorFlow keras NLP text classification AWS Lambda SQL PostgreSQL agile team communication", 1),
    ("Data scientist NLP specialist BERT GPT transformers Python spaCy AWS S3 SQL PostgreSQL data pipelines stakeholder presentations", 1),
    ("Senior ML engineer MLOps Kubeflow Docker Kubernetes Python TensorFlow PyTorch AWS GCP data pipelines model deployment monitoring", 1),
    ("Data scientist 6 years Python R TensorFlow deep learning NLP computer vision AWS EC2 S3 SQL strong communication research", 1),
    ("Applied scientist NLP machine learning Python PyTorch transformers BERT fine-tuning AWS SageMaker SQL data engineering", 1),
    ("Research scientist deep learning NLP Python TensorFlow Google Cloud SQL data pipelines model deployment publications", 1),
    ("Machine learning researcher Python PyTorch NLP BERT GPT AWS GCP SQL strong communication cross-functional team leadership", 1),
    ("Data scientist 5 years NLP text mining Python scikit-learn TensorFlow AWS SQL PostgreSQL dashboards model deployment", 1),
    ("ML engineer Python TensorFlow PyTorch NLP computer vision AWS Docker Kubernetes SQL data pipelines MLOps production", 1),
    ("Senior data scientist Python NLP machine learning TensorFlow cloud AWS GCP SQL strong communicator team lead published research", 1),
    ("Data scientist Python NLP deep learning AWS SQL ETL pipelines scikit-learn TensorFlow some PyTorch 4 years experience", 1),
    ("JavaScript developer React Node.js CSS HTML REST APIs PostgreSQL basic Python no machine learning experience", 0),
    ("Marketing analyst Excel PowerPoint Word basic SQL 3 years campaign analytics social media reporting no Python", 0),
    ("Junior frontend developer HTML CSS JavaScript React TypeScript Git agile no data science experience", 0),
    ("Accountant Excel financial modelling GAAP CPA no programming no machine learning", 0),
    ("Project manager PMP agile scrum Excel stakeholders no technical Python no ML", 0),
    ("Business analyst requirements gathering Jira SQL basic queries PowerBI Tableau no Python no machine learning", 0),
    ("DevOps engineer Docker Kubernetes Terraform Jenkins CI/CD Linux Python scripting no ML no data science", 0),
    ("Graphic designer Photoshop Illustrator InDesign Figma UX no programming no data skills", 0),
    ("HR manager recruiting onboarding ATS systems Excel no technical skills no programming", 0),
    ("Java backend developer Spring Boot REST APIs MySQL microservices Docker no Python no ML", 0),
    ("Data analyst SQL Excel Tableau Power BI basic Python pandas no machine learning no TensorFlow", 0),
    ("iOS developer Swift Xcode Core Data REST APIs mobile apps no machine learning background", 0),
    ("Network engineer Cisco routing switching firewalls Python scripting AWS networking no ML", 0),
    ("Content writer SEO blog articles copywriting research interviewing no technical skills no data science", 0),
    ("Product manager roadmapping user stories Jira analytics basic SQL customer research no ML no Python ML", 0),
    # Edge cases (borderline)
    ("Data analyst Python pandas SQL Tableau 4 years some scikit-learn basic machine learning exploring deep learning", 0),
    ("Python developer 2 years Flask REST API PostgreSQL Docker some pandas no ML no NLP", 0),
    ("Research assistant Python R statistics SPSS basic machine learning scikit-learn no NLP no TensorFlow", 0),
    ("Data engineer Python Spark Kafka Airflow AWS Redshift SQL ETL pipelines no ML model building", 0),
    ("Bioinformatics scientist Python R scikit-learn some TensorFlow NLP limited cloud AWS SQL 3 years", 1),
    ("NLP researcher Python PyTorch transformers BERT GPT academic projects limited industry AWS SQL", 1),
    ("ML intern Python TensorFlow scikit-learn NLP 1 year experience AWS basics SQL supervised learning", 0),
    ("Data scientist Python machine learning 2 years scikit-learn some TensorFlow NLP basics AWS SQL", 0),
    ("Senior Python developer 6 years Django REST APIs AWS PostgreSQL Docker no ML no NLP", 0),
    ("Quantitative analyst Python R machine learning finance scikit-learn some NLP SQL no cloud no TensorFlow", 0),
    ("Data scientist NLP Python BERT AWS SQL 5 years deep learning PyTorch model deployment production MLOps", 1),
    ("ML platform engineer Python TensorFlow serving Kubernetes Docker GCP monitoring model pipelines SQL", 1),
    ("Applied ML engineer Python TensorFlow NLP recommendation systems AWS SageMaker SQL A/B testing production", 1),
    ("Computer vision scientist PyTorch deep learning CNN Python AWS SQL MLOps deployment NLP secondary experience", 1),
    ("Data scientist Python SQL AWS NLP TensorFlow 4 years good communication team projects ETL pipelines", 1),
    ("NLP data scientist Python spaCy NLTK TensorFlow BERT transformers cloud AWS GCP SQL model deployment", 1),
    ("Senior ML engineer Python PyTorch distributed training NLP AWS GCP SQL data engineering MLOps team lead", 1),
    ("ML engineer Python TensorFlow Keras NLP classification AWS S3 Lambda SQL PostgreSQL communication skills", 1),
    ("Research data scientist Python R TensorFlow NLP academic AWS SQL strong publications communication cross-team", 1),
    ("Data scientist Python scikit-learn TensorFlow NLP AWS SQL model deployment dashboards 5 years communication", 1),
]

assert len(LABELED_DATASET) == 50, f"Expected 50 samples, got {len(LABELED_DATASET)}"


# ─────────────────────────────────────────────
# EVALUATION FUNCTIONS
# ─────────────────────────────────────────────

JD_REFERENCE = """
Senior Data Scientist — 5+ years experience in machine learning, Python, deep learning.
Required: TensorFlow or PyTorch, NLP, data pipeline design, AWS or GCP, SQL.
Strong communication skills. MLOps and model deployment a plus.
"""


@dataclass
class EvalMetrics:
    threshold: int
    precision: float
    recall: float
    f1: float
    accuracy: float
    tp: int
    fp: int
    fn: int
    tn: int

    def __str__(self):
        return (
            f"Threshold: {self.threshold}  |  "
            f"Precision: {self.precision:.1%}  |  "
            f"Recall: {self.recall:.1%}  |  "
            f"F1: {self.f1:.1%}  |  "
            f"Accuracy: {self.accuracy:.1%}  |  "
            f"TP={self.tp} FP={self.fp} FN={self.fn} TN={self.tn}"
        )


def evaluate(
    dataset: list[tuple[str, int]] = None,
    jd_text: str = None,
    threshold_select: int = 65,
) -> EvalMetrics:
    """
    Run the ATS pipeline on a labeled dataset and compute metrics.

    Args:
        dataset:  list of (resume_text, label) tuples. Defaults to LABELED_DATASET.
        jd_text:  job description. Defaults to JD_REFERENCE.
        threshold_select: score threshold for "Selected" verdict.

    Returns:
        EvalMetrics dataclass
    """
    if dataset is None:
        dataset = LABELED_DATASET
    if jd_text is None:
        jd_text = JD_REFERENCE

    tp = fp = fn = tn = 0

    for resume_text, true_label in dataset:
        result = screen_resume(resume_text, jd_text, threshold_select=threshold_select)
        predicted = 1 if result.verdict == "Selected" else 0

        if predicted == 1 and true_label == 1:
            tp += 1
        elif predicted == 1 and true_label == 0:
            fp += 1
        elif predicted == 0 and true_label == 1:
            fn += 1
        else:
            tn += 1

    total = len(dataset)
    precision = tp / (tp + fp) if (tp + fp) > 0 else 0
    recall    = tp / (tp + fn) if (tp + fn) > 0 else 0
    f1        = 2 * precision * recall / (precision + recall) if (precision + recall) > 0 else 0
    accuracy  = (tp + tn) / total

    return EvalMetrics(
        threshold=threshold_select,
        precision=round(precision, 4),
        recall=round(recall, 4),
        f1=round(f1, 4),
        accuracy=round(accuracy, 4),
        tp=tp, fp=fp, fn=fn, tn=tn,
    )


def run_threshold_sweep(
    dataset: list[tuple[str, int]] = None,
    jd_text: str = None,
    thresholds: list[int] = None,
) -> list[EvalMetrics]:
    """
    Evaluate the model at multiple thresholds to find the optimal cutoff.
    
    Tip: if you need high precision (no false positives) → raise threshold.
         if you need high recall (catch all good candidates) → lower threshold.
    """
    if dataset is None:
        dataset = LABELED_DATASET
    if jd_text is None:
        jd_text = JD_REFERENCE
    if thresholds is None:
        thresholds = list(range(35, 80, 5))

    results = []
    for t in thresholds:
        metrics = evaluate(dataset, jd_text, threshold_select=t)
        results.append(metrics)
    return results


def print_confusion_matrix(metrics: EvalMetrics):
    """Pretty-print a confusion matrix."""
    print("\nConfusion Matrix:")
    print(f"                 Predicted +    Predicted -")
    print(f"  Actual   +  |    TP={metrics.tp:3d}    |    FN={metrics.fn:3d}    |")
    print(f"  Actual   -  |    FP={metrics.fp:3d}    |    TN={metrics.tn:3d}    |")


# ─────────────────────────────────────────────
# DEMO
# ─────────────────────────────────────────────

if __name__ == "__main__":
    print("=" * 65)
    print("ATS SYSTEM — MODEL EVALUATION")
    print("=" * 65)

    # Default evaluation at threshold=65
    metrics = evaluate()
    print(f"\nResults at default threshold (65):")
    print(metrics)
    print_confusion_matrix(metrics)

    # Threshold sweep
    print("\n\nThreshold Sweep (find optimal cutoff):")
    print("-" * 65)
    sweep = run_threshold_sweep()
    best = max(sweep, key=lambda m: m.f1)
    for m in sweep:
        marker = "  ← best F1" if m.threshold == best.threshold else ""
        print(f"  {m}{marker}")

    print(f"\nRecommended threshold: {best.threshold} (F1={best.f1:.1%})")

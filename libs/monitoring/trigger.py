# libs/monitoring/trigger.py
import pandas as pd

# Define our North-Star KPIs from the project blueprint
KPI_THRESHOLDS = {
    "min_avg_correctness": 4.0, # Corresponds to an 80% score, close to our 85% target
    "max_avg_cost_usd": 0.05,
    "max_avg_latency_s": 4.0
}

def trigger_fine_tuning_pipeline():
    """
    This is a placeholder function (a "stub").
    In a real MLOps system, this would make an API call to a service
    like Prefect, Kubeflow, or AWS Step Functions to launch a
    pre-defined fine-tuning or prompt engineering workflow.
    """
    print("\n" + "="*20 + " TRIGGER ACTIVATED " + "="*20)
    print("Simulating fine-tuning pipeline kickoff...")
    print("Step 1: Exporting recent low-score queries and responses for dataset creation.")
    print("Step 2: Calling cloud service to launch a prompt optimization job.")
    print("Step 3: Monitoring job for completion.")
    print("="*60 + "\n")

def check_performance_kpis(report_path: str) -> bool:
    """
    Analyzes an evaluation report and checks against KPI thresholds.

    Args:
        report_path (str): The path to the evaluation_report.csv file.

    Returns:
        bool: True if a KPI has been breached (performance is bad), False otherwise.
    """
    try:
        df = pd.read_csv(report_path)
    except FileNotFoundError:
        print(f"Warning: Evaluation report not found at {report_path}. Skipping check.")
        return False

    # Calculate the current average metrics
    avg_correctness = df["correctness_score"].mean()
    avg_cost = df["cost_usd"].mean()
    avg_latency = df["latency_s"].mean()
    
    print("\n--- Current System Performance ---")
    print(f"Avg Correctness: {avg_correctness:.2f} (Threshold: >= {KPI_THRESHOLDS['min_avg_correctness']})")
    print(f"Avg Cost (USD): ${avg_cost:.6f} (Threshold: <= {KPI_THRESHOLDS['max_avg_cost_usd']})")
    print(f"Avg Latency (s): {avg_latency:.2f}s (Threshold: <= {KPI_THRESHOLDS['max_avg_latency_s']})")
    
    # Check if any KPI has been breached
    kpi_breached = False
    if avg_correctness < KPI_THRESHOLDS["min_avg_correctness"]:
        print(f"[BREACH] Average correctness ({avg_correctness:.2f}) is below the threshold.")
        kpi_breached = True
        
    # Add checks for other KPIs if needed
    # if avg_cost > KPI_THRESHOLDS["max_avg_cost_usd"]: ...
    
    return kpi_breached
# run_monitoring_check.py
import os
from libs.monitoring.trigger import check_performance_kpis, trigger_fine_tuning_pipeline

# Configuration
REPORT_PATH = "data/evaluation_report.csv"

def main():
    """
    Simulates a periodic job that checks system performance and
    triggers a response if KPIs are not met.
    """
    print("--- Running Daily Performance Monitoring Check ---")
    
    # Check the latest evaluation report against our KPIs
    performance_is_degraded = check_performance_kpis(REPORT_PATH)
    
    # If a KPI was breached, take action
    if performance_is_degraded:
        trigger_fine_tuning_pipeline()
    else:
        print("\n[INFO] System performance is healthy. No action needed.")

if __name__ == "__main__":
    main()
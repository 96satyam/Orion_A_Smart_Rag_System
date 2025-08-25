# temp.py (or any temporary script name)

project_knowledge = """
Project Blueprint: Orion - Adaptive LLM Orchestration System
Core Objective: Build a self-optimizing RAG pipeline that dynamically routes queries to optimal LLMs (GPT-4/Mixtral/Local Quantized) based on cost, latency, and complexity, with multi-agent debate and auto-tuning.

---

Orion: build plan (modular, small components)
north-star KPIs (so you know you’re winning)
P95 latency ≤ 1.5s (simple) / ≤ 4s (complex)
Accuracy (human eval or golden set) ≥ 90%
Cost/query ≤ $0.05 at parity accuracy vs baseline
Hallucination rate ≤ 10%
Uptime ≥ 99% (dev) with zero-downtime deploys
"""

# --- THIS IS THE FIX ---
# We explicitly tell Python to open the file using the UTF-8 encoding,
# which can handle special characters like '≤'.
with open("data/project_orion_knowledge_base.txt", "w", encoding="utf-8") as f:
    f.write(project_knowledge)

print("Project knowledge base saved successfully with UTF-8 encoding.")
# CSE 445 Assignment #3: Tabular Q-Learning & Autonomous Local LLM ML Agent

**Author:** ASM Tayeeb  
**Student ID:** 2231942042  
**Course:** CSE 445: Machine Learning (Section 6) — North South University  
**Instructor:** Dr. Mohammad Abdul Qayum  

## Repository Structure

- `problem1_q_learning.py` — Problem #1: Tabular Q-Learning in a 2x2 GridWorld (500 episodes, decaying epsilon-greedy, Q-table convergence & optimal policy verification).
- `ml_tools.py` — Problem #2: 6 ML tools (3 baseline + 3 advanced: `tune_hyperparameters`, `feature_selection_and_pca`, `train_regularized_pytorch_mlp` with Dropout, BatchNorm1d, LR schedulers, and NaN/parameter guardrails).
- `react_agent.py` — Problem #2: Local Ollama ReAct loop controller (`Thought -> Action -> Action Input -> Observation -> Final Answer`) with self-healing error recovery and token/latency telemetry.
- `benchmark_runner.py` — Executes 3 multi-step reasoning traces (including a deliberate self-healing recovery test and a 3-algorithm x 2-dataset cross-validation benchmark) and saves logs to `logs/`.
- `requirements.txt` — Python dependencies.

## Quick Setup in Windows WSL2 (Ubuntu 22.04 / 24.04 LTS)

```powershell
# 1. PowerShell (Admin) — install WSL2 Ubuntu if not installed
wsl --install -d Ubuntu-22.04
```

```bash
# 2. Inside Ubuntu WSL2 terminal
mkdir -p ~/cse445_agent && cd ~/cse445_agent
# Copy the repository files into ~/cse445_agent

python3 -m venv venv
source venv/bin/activate
pip install --upgrade pip
pip install -r requirements.txt

# 3. Install and start Ollama locally
curl -fsSL https://ollama.com/install.sh | sh
ollama serve &
ollama pull llama3.2:3b

# 4. Run Problem #1 Q-Learning
python problem1_q_learning.py

# 5. Verify ML tools offline (sanity check)
python benchmark_runner.py --offline-check

# 6. Run full live Autonomous ReAct Agent benchmarks & capture logs
python benchmark_runner.py --model llama3.2:3b
```

After Step 6 finishes, inspect `logs/execution_logs.txt` and `logs/latency_benchmark.md` for all 3 multi-step traces and measured WSL2 inference latency metrics.

"""
CSE 445: Machine Learning - Assignment #3 (Problem #2)
react_agent.py: Autonomous Local LLM ReAct Controller with Self-Healing & Latency Telemetry
Author: ASM Tayeeb (ID: 2231942042)
"""

import os
import re
import json
import time
import inspect
import requests
from datetime import datetime
from typing import Dict, Any, List, Tuple

from ml_tools import AVAILABLE_TOOLS

OLLAMA_URL = os.environ.get("OLLAMA_URL", "http://127.0.0.1:11434/api/generate")
MODEL_NAME = os.environ.get("OLLAMA_MODEL", "llama3.2:3b")

SYSTEM_PROMPT = """You are an expert Autonomous Machine Learning Assistant running locally in WSL2.
You solve machine learning problems by reasoning step-by-step and invoking external Python tools.

You have access to the following 6 tools:
1. load_dataset_summary(dataset_name: str)
   - Datasets: "iris", "wine", "breast_cancer". Returns sample count, features, classes, missing values.
2. train_sklearn_model(dataset_name: str, model_type: str, test_size: float = 0.2)
   - Models: "decision_tree", "logistic_regression", "random_forest". Returns test accuracy, macro F1, and 5-fold CV mean/std.
3. train_pytorch_mlp(dataset_name: str, hidden_dim: int = 32, epochs: int = 50, lr: float = 0.01)
   - Baseline PyTorch 2-layer MLP classifier. Returns final_loss and test_accuracy.
4. tune_hyperparameters(dataset_name: str, model_type: str = "svc", search_type: str = "grid", cv: int = 5)
   - Runs GridSearchCV ("grid") or RandomizedSearchCV ("random") for "svc" (Kernel SVM) or "decision_tree".
5. feature_selection_and_pca(dataset_name: str, method: str = "pca", n_components: int = 2, direction: str = "forward")
   - Runs PCA ("pca") or Sequential Feature Selection ("sfs") with 5-fold CV Logistic Regression.
6. train_regularized_pytorch_mlp(dataset_name: str, hidden_dims: list = [64, 32], dropout_rate: float = 0.2, use_batchnorm: bool = True, epochs: int = 80, lr: float = 0.01, scheduler_type: str = "step")
   - Trains a regularized PyTorch MLP with BatchNorm1d, Dropout, and LR scheduler ("step" or "plateau").

STRICT OUTPUT FORMAT:
When calling a tool, output ONLY these three fields and STOP immediately (do NOT fabricate Observation):
Thought: Explain your reasoning clearly.
Action: exact_tool_name
Action Input: {"param_name": "value"}

SELF-HEALING PROTOCOL:
If an Observation contains an "error" or recovery hint (e.g., invalid parameter, shape mismatch, NaN/exploding loss, or unknown model):
- Do NOT stop or apologize prematurely.
- Analyze the root cause in your next Thought.
- Invoke the tool again with corrected valid arguments.

When all required experiments are complete, output:
Thought: I have gathered all necessary experimental observations.
Final Answer: Your comprehensive analytical response (including Markdown tables when requested).

Begin!
"""


def query_local_llm(prompt: str, model_name: str = MODEL_NAME, temperature: float = 0.1) -> Tuple[str, Dict[str, Any]]:
    """Queries the local Ollama REST endpoint and returns text plus latency telemetry."""
    payload = {
        "model": model_name,
        "prompt": prompt,
        "stream": False,
        "options": {
            "temperature": temperature,
            "stop": ["Observation:"],
        },
    }
    t0 = time.perf_counter()
    response = requests.post(OLLAMA_URL, json=payload, timeout=180)
    wall_time_s = time.perf_counter() - t0

    if response.status_code != 200:
        raise RuntimeError(f"Ollama HTTP {response.status_code}: {response.text}")

    data = response.json()
    text = data.get("response", "").strip()

    # Extract Ollama nanosecond timing telemetry
    total_dur_s = data.get("total_duration", 0) / 1e9
    load_dur_s = data.get("load_duration", 0) / 1e9
    prompt_eval_dur_s = data.get("prompt_eval_duration", 0) / 1e9
    eval_dur_s = data.get("eval_duration", 0) / 1e9
    prompt_tokens = data.get("prompt_eval_count", 0)
    eval_tokens = data.get("eval_count", 0)
    tokens_per_sec = (eval_tokens / eval_dur_s) if eval_dur_s > 0 else 0.0

    telemetry = {
        "model": model_name,
        "wall_time_s": round(wall_time_s, 3),
        "ollama_total_s": round(total_dur_s, 3),
        "model_load_s": round(load_dur_s, 3),
        "prompt_eval_s": round(prompt_eval_dur_s, 3),
        "eval_s": round(eval_dur_s, 3),
        "prompt_tokens": prompt_tokens,
        "eval_tokens": eval_tokens,
        "tokens_per_sec": round(tokens_per_sec, 2),
    }
    return text, telemetry


def _extract_json_object(raw_text: str) -> str:
    """Extracts the first balanced JSON object {...} from LLM Action Input text."""
    start = raw_text.find("{")
    if start == -1:
        return ""
    depth = 0
    in_string = False
    escape = False
    for i in range(start, len(raw_text)):
        ch = raw_text[i]
        if escape:
            escape = False
            continue
        if ch == "\\":
            escape = True
            continue
        if ch == '"':
            in_string = not in_string
            continue
        if not in_string:
            if ch == "{":
                depth += 1
            elif ch == "}":
                depth -= 1
                if depth == 0:
                    return raw_text[start : i + 1]
    return raw_text[start:]


def parse_action(llm_output: str) -> Tuple[str, str]:
    """Parses Action and Action Input JSON string from ReAct LLM output."""
    action_match = re.search(r"Action:\s*([a-zA-Z0-9_]+)", llm_output)
    input_idx = llm_output.find("Action Input:")
    if not action_match or input_idx == -1:
        return "", ""
    tool_name = action_match.group(1).strip()
    after_label = llm_output[input_idx + len("Action Input:") :].strip()
    json_str = _extract_json_object(after_label)
    return tool_name, json_str


def execute_tool_with_recovery(tool_name: str, raw_json_input: str) -> Tuple[str, bool]:
    """
    Executes a registered ML tool with structured self-healing diagnostics.
    Returns (observation_string, had_error_flag).
    """
    if tool_name not in AVAILABLE_TOOLS:
        valid = list(AVAILABLE_TOOLS.keys())
        err = json.dumps({
            "error": f"Tool '{tool_name}' is not recognized.",
            "valid_tools": valid,
            "recovery_hint": f"Choose one of {valid} and retry.",
        })
        return f"\nObservation: {err}\n", True

    try:
        kwargs = json.loads(raw_json_input)
        if not isinstance(kwargs, dict):
            raise ValueError("Action Input must be a JSON object mapping parameter names to values.")
    except Exception as parse_err:
        sig = str(inspect.signature(AVAILABLE_TOOLS[tool_name]))
        err = json.dumps({
            "error": f"JSON parse error in Action Input: {parse_err}",
            "expected_signature": f"{tool_name}{sig}",
            "recovery_hint": "Return strictly valid double-quoted JSON for Action Input.",
        })
        return f"\nObservation: {err}\n", True

    try:
        tool_fn = AVAILABLE_TOOLS[tool_name]
        tool_res = tool_fn(**kwargs)
        had_error = False
        try:
            parsed = json.loads(tool_res)
            if isinstance(parsed, dict) and "error" in parsed:
                had_error = True
        except Exception:
            pass
        return f"\nObservation: {tool_res}\n", had_error
    except TypeError as type_err:
        sig = str(inspect.signature(AVAILABLE_TOOLS[tool_name]))
        err = json.dumps({
            "error": f"Invalid argument signature for '{tool_name}': {type_err}",
            "expected_signature": f"{tool_name}{sig}",
            "recovery_hint": "Match parameter names strictly to expected_signature and retry.",
        })
        return f"\nObservation: {err}\n", True
    except Exception as exc:
        err = json.dumps({
            "error": f"Runtime exception in '{tool_name}': {type(exc).__name__}: {exc}",
            "recovery_hint": "Inspect the error message, adjust arguments (e.g., smaller lr or valid n_components), and retry.",
        })
        return f"\nObservation: {err}\n", True


def run_agent_loop(
    user_query: str,
    max_iterations: int = 12,
    model_name: str = MODEL_NAME,
    log_path: str = None,
) -> Dict[str, Any]:
    """Runs the cyclic ReAct loop with self-healing error recovery and latency logging."""
    prompt = f"{SYSTEM_PROMPT}\nUser Query: {user_query}\n"
    trace_lines: List[str] = [
        "=" * 78,
        f"TIMESTAMP : {datetime.now().isoformat(timespec='seconds')}",
        f"MODEL     : {model_name}",
        f"USER QUERY: {user_query}",
        "=" * 78,
    ]
    step_metrics: List[Dict[str, Any]] = []
    recovery_events = 0
    final_answer = ""
    completed = False

    print("\n".join(trace_lines))

    for step in range(1, max_iterations + 1):
        step_header = f"\n--- Step {step} ---"
        print(step_header)
        trace_lines.append(step_header)

        llm_output, telemetry = query_local_llm(prompt, model_name=model_name)
        telemetry["step"] = step
        step_metrics.append(telemetry)

        print(llm_output)
        trace_lines.append(llm_output)
        meta_line = (
            f"[Telemetry] wall={telemetry['wall_time_s']}s | "
            f"tokens={telemetry['eval_tokens']} | speed={telemetry['tokens_per_sec']} tok/s"
        )
        print(meta_line)
        trace_lines.append(meta_line)

        prompt += llm_output + "\n"

        if "Final Answer:" in llm_output:
            final_answer = llm_output.split("Final Answer:", 1)[1].strip()
            done_msg = "\n>>> Task Completed Successfully!"
            print(done_msg)
            trace_lines.append(done_msg)
            completed = True
            break

        tool_name, raw_json = parse_action(llm_output)
        if tool_name and raw_json:
            t_tool0 = time.perf_counter()
            observation, had_error = execute_tool_with_recovery(tool_name, raw_json)
            tool_elapsed = round(time.perf_counter() - t_tool0, 3)
            telemetry["tool_name"] = tool_name
            telemetry["tool_time_s"] = tool_elapsed
            telemetry["error_triggered"] = had_error
            if had_error:
                recovery_events += 1
                observation += (
                    "System Self-Healing Directive: The previous tool call returned an error. "
                    "Diagnose the root cause in your next Thought and retry with corrected parameters.\n"
                )
            print(observation.strip())
            trace_lines.append(observation.strip())
            prompt += observation
        else:
            recovery_events += 1
            nudge = (
                "\nObservation: Format error. You must respond with either "
                "(Thought / Action / Action Input with valid JSON) OR (Thought / Final Answer).\n"
            )
            print(nudge.strip())
            trace_lines.append(nudge.strip())
            prompt += nudge

    full_trace = "\n".join(trace_lines)
    if log_path:
        os.makedirs(os.path.dirname(log_path) or ".", exist_ok=True)
        with open(log_path, "w", encoding="utf-8") as f:
            f.write(full_trace + "\n")

    return {
        "completed": completed,
        "steps_used": len(step_metrics),
        "recovery_events": recovery_events,
        "final_answer": final_answer,
        "step_metrics": step_metrics,
        "trace_text": full_trace,
    }


if __name__ == "__main__":
    task = (
        "Analyze the breast_cancer dataset, train a Random Forest and a PyTorch MLP on it, "
        "compare their accuracies, and recommend the best model for clinical screening."
    )
    run_agent_loop(task, max_iterations=8, log_path="logs/trace_baseline.log")

import argparse
import time

import mlflow
import pandas as pd

from src import config
from src.classifier import classify
from src.data import file_hash, load_eval_set
from src.llm_client import get_client
from src.prompts import list_prompts, load_prompt, prompt_hash


def parse_args():
    parser = argparse.ArgumentParser(description="Prompts ko eval set par evaluate karo")
    parser.add_argument("--split", default="dev", choices=["dev", "test"])
    parser.add_argument("--limit", type=int, default=None, help="Sirf pehli N rows (smoke test)")
    parser.add_argument("--prompts", nargs="+", default=None, help="Prompt names (default: sab)")
    return parser.parse_args()


def evaluate_prompt(client, prompt_name, df, split):
    system_prompt = load_prompt(prompt_name)
    results = []

    with mlflow.start_run(run_name=f"{prompt_name}-{split}"):
        mlflow.log_params({
            "model": config.MODEL,
            "temperature": config.TEMPERATURE,
            "prompt_name": prompt_name,
            "prompt_hash": prompt_hash(system_prompt),
            "split": split,
            "n_samples": len(df),
            "data_hash": file_hash(config.EVAL_SET_PATH),
        })
        mlflow.log_text(system_prompt, "prompt.txt")

        for i, row in df.iterrows():
            out = classify(client, row["text"], system_prompt)
            out.update({"id": row["id"], "text": row["text"], "expected": row["label"]})
            out["correct"] = out["prediction"] == row["label"]
            results.append(out)

            mark = "OK" if out["correct"] else "X"
            print(f"[{i + 1}/{len(df)}] {out['expected']:>8} -> {out['prediction']:<8} {mark}")
            time.sleep(config.REQUEST_DELAY_SECONDS)

        res = pd.DataFrame(results)
        metrics = {
            "accuracy": res["correct"].mean(),
            "invalid_rate": (res["prediction"] == "invalid").mean(),
            "avg_latency": res["latency"].mean(),
            "total_input_tokens": int(res["input_tokens"].sum()),
            "total_output_tokens": int(res["output_tokens"].sum()),
        }
        mlflow.log_metrics(metrics)
        mlflow.log_table(res, artifact_file="predictions.json")

    print(
        f"\n{prompt_name}: accuracy={metrics['accuracy']:.1%}, "
        f"invalid={metrics['invalid_rate']:.1%}, "
        f"latency={metrics['avg_latency']:.2f}s\n"
    )
    return metrics


def main():
    args = parse_args()

    if args.split == "test":
        answer = input("Test set sirf final evaluation ke liye hai. Pakka? (yes/no): ")
        if answer.strip().lower() != "yes":
            raise SystemExit("Theek hai, dev par chalao.")

    mlflow.set_tracking_uri(config.MLFLOW_TRACKING_URI)
    mlflow.set_experiment(config.MLFLOW_EXPERIMENT)
    mlflow.openai.autolog()

    client = get_client()
    df = load_eval_set(args.split)
    if args.limit:
        df = df.head(args.limit)

    prompt_names = args.prompts or list_prompts()
    print(f"Split: {args.split} | Rows: {len(df)} | Prompts: {prompt_names}\n")

    for name in prompt_names:
        evaluate_prompt(client, name, df, args.split)

    mlflow.flush_trace_async_logging()
    print("Done! MLflow: http://127.0.0.1:5000")


if __name__ == "__main__":
    main()

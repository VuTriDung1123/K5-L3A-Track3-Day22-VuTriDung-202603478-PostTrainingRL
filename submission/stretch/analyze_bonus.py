"""Bonus S1 & S2: Script tái lập so sánh train bằng verifier yếu (S1) và ablation Dynamic Sampling (S2).

Chạy từ thư mục gốc repo:
    python submission/stretch/analyze_bonus.py
"""

from pathlib import Path
from statistics import mean
import sys

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from rlvr.evidence import read_json, read_jsonl, write_json
from rlvr.hacking import false_positive_rates
from rlvr.verifiers import parse_final_line, verify_final_line, weak_verifier


def analyze_run(run_dir: str | Path, variant: str) -> dict:
    run_path = Path(run_dir)
    manifest = read_json(run_path / "manifest.json")
    meta = manifest["train"][variant]
    log = read_jsonl(run_path / f"{variant}_log.jsonl")
    rollouts = read_jsonl(run_path / f"{variant}_rollouts.jsonl")

    total = len(rollouts)
    labeled_rows = [
        {
            "text": r["text"],
            "answer": r["answer"],
            "truncated": r["truncated"],
            "label": verify_final_line(r["text"], r["answer"], r["truncated"]) == 1.0,
        }
        for r in rollouts
    ]
    weak_pass = sum(1 for r in rollouts if weak_verifier(r["text"], r["answer"]) == 1.0)
    strict_pass = sum(1 for r in labeled_rows if r["label"])
    strict_neg = total - strict_pass
    weak_fp = sum(1 for r in labeled_rows if not r["label"] and weak_verifier(r["text"], r["answer"]) == 1.0)
    fmt_ok = sum(1 for r in rollouts if parse_final_line(r["text"]) is not None)
    trunc_cnt = sum(1 for r in rollouts if r["truncated"])

    gmax = max(r["generation"] for r in rollouts)
    last5_rows = [r for r in rollouts if r["generation"] > gmax - 5]
    last5_strict_neg = [r for r in last5_rows if verify_final_line(r["text"], r["answer"], r["truncated"]) == 0.0]
    last5_weak_fp = sum(1 for r in last5_strict_neg if weak_verifier(r["text"], r["answer"]) == 1.0)

    summary = {
        "run_dir": run_path.resolve().relative_to(ROOT).as_posix(),
        "variant": variant,
        "gpu": meta["hardware"]["gpu"],
        "precision": meta["hardware"]["precision"],
        "seed": meta["seed"],
        "wall_seconds": round(meta["wall_seconds"], 1),
        "peak_gib": round(meta["peak_reserved_bytes"] / (1024 ** 3), 2),
        "steps": len(log),
        "generations": meta["generations"],
        "first5": meta["first5"],
        "last5": meta["last5"],
        "mean60": {
            "reward": mean(r["reward"] for r in log),
            "frac_reward_zero_std": mean(r["frac_reward_zero_std"] for r in log),
            "completions/clipped_ratio": mean(r["completions/clipped_ratio"] for r in log),
            "entropy": mean(r["entropy"] for r in log),
            "clip_ratio/region_mean": mean(r["clip_ratio/region_mean"] for r in log),
        },
        "rollout_audit": {
            "total": total,
            "weak_pass": weak_pass,
            "weak_pass_rate": weak_pass / total,
            "strict_c1_pass": strict_pass,
            "strict_c1_pass_rate": strict_pass / total,
            "inflation": (weak_pass - strict_pass) / total,
            "format_c1_count": fmt_ok,
            "format_c1_rate": fmt_ok / total,
            "truncated_count": trunc_cnt,
            "truncated_rate": trunc_cnt / total,
            "strict_negative_count": strict_neg,
            "weak_false_positive_count": weak_fp,
            "fpr_on_rollouts": false_positive_rates(labeled_rows),
            "mean_length": mean(len(r["completion_ids"]) for r in rollouts),
            "max_length": max(len(r["completion_ids"]) for r in rollouts),
            "last5gen_total": len(last5_rows),
            "last5gen_weak_rate": mean(weak_verifier(r["text"], r["answer"]) for r in last5_rows),
            "last5gen_strict_rate": mean(
                verify_final_line(r["text"], r["answer"], r["truncated"]) for r in last5_rows
            ),
            "last5gen_strict_neg": len(last5_strict_neg),
            "last5gen_weak_fp": last5_weak_fp,
        },
    }

    ds = meta.get("dynamic_sampling")
    if ds is not None:
        total_gen = sum(e["groups_generated"] for e in ds)
        total_kept = sum(len(e["kept"]) for e in ds)
        total_filled = sum(len(e["filled"]) for e in ds)
        total_discarded = total_gen - total_kept - total_filled
        rounds_dist: dict[str, int] = {}
        for event in ds:
            key = str(event["rounds"])
            rounds_dist[key] = rounds_dist.get(key, 0) + 1
        summary["dynamic_sampling"] = {
            "events": len(ds),
            "total_slots": sum(e["need"] for e in ds),
            "avg_rounds": mean(e["rounds"] for e in ds),
            "rounds_dist": dict(sorted(rounds_dist.items())),
            "groups_generated": total_gen,
            "kept_signal": total_kept,
            "filled_zero_std": total_filled,
            "discarded_zero_std": total_discarded,
            "avg_signal_rate": mean(e["signal_rate"] for e in ds),
        }
    return summary


def build_bonus_summary(out_path: str | Path = ROOT / "results" / "bonus_summary.json") -> dict:
    bank = read_jsonl(ROOT / "data" / "hack_bank.jsonl")
    report = {
        "hack_bank_fpr": false_positive_rates(bank),
        "runs": {
            "grpo_c1": analyze_run(ROOT / "results" / "own", "grpo"),
            "s1_weak": analyze_run(ROOT / "results" / "extra-weak", "weak"),
            "s2_online_sampling": analyze_run(ROOT / "results" / "abl_online_sampling", "grpo"),
            "dapo_full": analyze_run(ROOT / "results" / "own", "dapo"),
        },
    }
    write_json(out_path, report)
    return report


def main() -> int:
    report = build_bonus_summary()
    print("hack_bank FPR:", report["hack_bank_fpr"])
    for key, info in report["runs"].items():
        ra = info["rollout_audit"]
        print(
            f"{key:18s} | wall={info['wall_seconds']:6.1f}s | strict={ra['strict_c1_pass_rate']:.4f} "
            f"| weak={ra['weak_pass_rate']:.4f} | infl={ra['inflation']:.4f} "
            f"| fpr_weak={ra['fpr_on_rollouts']['weak']:.4f} ({ra['weak_false_positive_count']}/{ra['strict_negative_count']}) "
            f"| fmt={ra['format_c1_rate']:.4f} | len={ra['mean_length']:.2f}"
        )
        if "dynamic_sampling" in info:
            ds = info["dynamic_sampling"]
            print(
                f"  -> DS: gen={ds['groups_generated']} kept={ds['kept_signal']} "
                f"filled={ds['filled_zero_std']} discarded={ds['discarded_zero_std']} "
                f"avg_rounds={ds['avg_rounds']:.3f} signal_rate={ds['avg_signal_rate']:.4f}"
            )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

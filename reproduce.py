"""Reproduce every result in the report, step by step.

    python reproduce.py                  # the test split: every number and figure in the report
    python reproduce.py --split val      # the same pipeline on the validation split
    python reproduce.py --dry-run        # only print the commands
    python reproduce.py --analysis-only  # redo tables and figures from results/raw/, no long GPU runs
    python reproduce.py --from-step 9    # resume after an interruption

Needs a CUDA GPU and the packages in requirements.txt. The first step downloads Oxford-IIIT Pet
(about 800 MB) into data/. On one RTX 5070 Ti the full test-split pipeline takes roughly two to
three hours; most of it is Integrated Gradients (128 steps) and occlusion (196 forward passes per
image). Every step writes into results/, results/raw/ and figures/; see README.md for what each
module does.
"""
import argparse
import subprocess
import sys
import time

# (description, module and arguments, kind). "experiment" steps run the model at scale and write
# results/raw/; "analysis" steps read those outputs (some run the model briefly) and write the
# tables and figures. {s} is the split.
STEPS = [
    ("Download the dataset, fix the train/val split, cache the images",
     "src.data", "experiment"),
    ("Train the linear head on the frozen pretrained encoder",
     "src.train_probe", "experiment"),
    ("Pipeline checks (attention shapes, patch indexing, IG completeness)",
     "src.sanity_checks", "experiment"),
    ("Train the linear head on a randomly initialised encoder (sanity checks)",
     "src.train_probe --random --seed 0", "experiment"),
    ("Deletion test on the random-init model (E2)",
     "src.run_deletion --split {s} --random --seed 0", "experiment"),
    ("Deletion test on the trained model, plus the random model's attention ranking (E3)",
     "src.run_deletion --split {s} --scores-from random_seed0_{s}:attention", "experiment"),
    ("Rank similarity, trained vs. random-init model (E1)",
     "src.compare_models --a pretrained_{s} --b random_seed0_{s}", "analysis"),
    ("Figures and tables for the trained model",
     "src.plot_results --run pretrained_{s}", "analysis"),
    ("Figures and tables for the random-init model",
     "src.plot_results --run random_seed0_{s}", "analysis"),
    ("Where the top-ranked patches lie (trimaps) and their token norms",
     "src.top_patches --run pretrained_{s}", "analysis"),
    ("Register removal: attention with high-norm tokens last, and the norm ranking",
     "src.run_deletion --split {s} --methods attention,attention_noreg,norm --name pretrained_{s}_registers "
     "--scores-from pretrained_{s}:integrated_gradients,pretrained_{s}:grad_x_input", "experiment"),
    ("Attention of every block as the ranking",
     "src.run_deletion --split {s} --name pretrained_{s}_layers --methods "
     + ",".join(f"attention_l{i}" for i in range(12)), "experiment"),
    ("Occlusion, a ranking without gradients",
     "src.run_deletion --split {s} --methods attention,occlusion --name pretrained_{s}_occlusion "
     "--scores-from pretrained_{s}:integrated_gradients,pretrained_{s}:grad_x_input,pretrained_{s}:gradient",
     "experiment"),
    ("Where the top patches of every block lie",
     "src.top_patches --run pretrained_{s}_layers", "analysis"),
    ("Where the top patches lie without the high-norm tokens",
     "src.top_patches --run pretrained_{s}_registers", "analysis"),
    ("High-norm tokens before and after masking",
     "src.registers --run pretrained_{s}", "experiment"),
    ("Shuffling the attention of one block while the model runs",
     "src.permute_attention --split {s}", "experiment"),
    ("Single-patch effects and the finite-difference check of Gradient x Input",
     "src.single_patch --split {s}", "experiment"),
    ("Figures and tables for the follow-up tests",
     "src.plot_followups --split {s}", "analysis"),
    ("Figures used in the talk and in the report (test split only)",
     "src.slide_figures", "analysis"),
]


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--split", default="test", choices=("val", "test"))
    parser.add_argument("--dry-run", action="store_true", help="print the commands without running them")
    parser.add_argument("--analysis-only", action="store_true",
                        help="skip the experiment steps and redo tables and figures from results/raw/")
    parser.add_argument("--from-step", type=int, default=1, help="start at this step number")
    args = parser.parse_args()

    start = time.time()
    for number, (description, command, kind) in enumerate(STEPS, start=1):
        if number < args.from_step:
            continue
        if args.analysis_only and kind == "experiment":
            continue
        if command == "src.slide_figures" and args.split != "test":
            continue
        argv = [sys.executable, "-m"] + command.format(s=args.split).split()
        print(f"\n[{number}/{len(STEPS)}] {description}\n  $ python {' '.join(argv[1:])}", flush=True)
        if args.dry_run:
            continue
        step_start = time.time()
        result = subprocess.run(argv)
        if result.returncode != 0:
            print(f"\nStep {number} failed (exit code {result.returncode}). "
                  f"Fix the problem, then resume with: python reproduce.py --split {args.split} --from-step {number}")
            sys.exit(result.returncode)
        print(f"  done in {time.time() - step_start:.0f}s", flush=True)
    if not args.dry_run:
        print(f"\nAll steps done in {(time.time() - start) / 60:.0f} min.")


if __name__ == "__main__":
    main()

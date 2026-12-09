"""
Run the SAC + HER baseline (goal coordinates + Hindsight Experience Replay).
Same runner as run_sac.py, only different defaults:

    python sac/run_sac_her.py --quick --set epochs=80 change_epoch=40 --workers 6   # -> sac/sac_quick_her/
    python sac/run_sac_her.py --workers 8                                            # -> sac/sac_results_her/
    python sac/run_sac_her.py --variants sac_her_frozen --workers 8

The agent observes the GOAL COORDINATES (privileged information compared with the
motivational engine); it is the upper reference of standard goal-conditioned RL.
"""
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(HERE))

argv = sys.argv[1:]
if "--variants" not in argv:
    argv += ["--variants", "sac_her"]
if "--out" not in argv:
    argv += ["--out", os.path.join(HERE, "sac_quick_her" if "--quick" in argv else "sac_results_her")]
sys.argv = [sys.argv[0]] + argv

from sac.run_sac import main  # noqa: E402

if __name__ == "__main__":
    main()

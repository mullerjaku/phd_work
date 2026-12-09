"""
Run the SAC + RND baseline WITH the direction to the goal in the observation
(variant sac_rnd_dir). Same runner as run_sac.py, only different defaults:

    python sac/run_sac_dir.py --quick --set epochs=80 change_epoch=40 --workers 6   # -> sac/sac_quick_dir/
    python sac/run_sac_dir.py --workers 8                                            # -> sac/sac_results_dir/
    python sac/run_sac_dir.py --variants sac_rnd_dir_frozen --workers 8

The agent additionally observes the unit vector from the end-effector to the goal.
This is PRIVILEGED information compared with the motivational engine (which only
perceives distances) and serves to test how much of the SAC result is caused by the
missing goal direction.
"""
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(HERE))

argv = sys.argv[1:]
if "--variants" not in argv:
    argv += ["--variants", "sac_rnd_dir"]
if "--out" not in argv:
    argv += ["--out", os.path.join(HERE, "sac_quick_dir" if "--quick" in argv else "sac_results_dir")]
sys.argv = [sys.argv[0]] + argv

from sac.run_sac import main  # noqa: E402

if __name__ == "__main__":
    main()

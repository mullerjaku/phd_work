"""
Installs the FetchReach XML files with the physical walls (assets/fetch/*.xml) into the
installed gymnasium-robotics package, and checks that the walls are loaded.

    python install_walls.py            # copy + check (originals kept as *.xml.orig)
    python install_walls.py --check    # only check

The simulation uses gym.make("FetchReach-v4"), which loads the XML from the package, so on a new
machine (MetaCentrum, Colab, ...) the walls exist only after this step.
"""
import os
import sys
import shutil
import hashlib
import argparse

HERE = os.path.dirname(os.path.abspath(__file__))
REPO_ASSETS = os.path.join(HERE, "assets", "fetch")


def md5(p):
    return hashlib.md5(open(p, "rb").read()).hexdigest()


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--check", action="store_true")
    args = ap.parse_args()

    import gymnasium_robotics
    target = os.path.join(os.path.dirname(gymnasium_robotics.__file__), "envs", "assets", "fetch")
    print(f"gymnasium_robotics {getattr(gymnasium_robotics, '__version__', '?')}: {target}")
    files = sorted(f for f in os.listdir(REPO_ASSETS) if f.endswith(".xml")) if os.path.isdir(REPO_ASSETS) else []
    if not files:
        sys.exit(f"No XML files in {REPO_ASSETS}.")

    ok = True
    for f in files:
        src, dst = os.path.join(REPO_ASSETS, f), os.path.join(target, f)
        if not args.check:
            if os.path.exists(dst) and not os.path.exists(dst + ".orig"):
                shutil.copy2(dst, dst + ".orig")
            shutil.copy2(src, dst)
        same = os.path.exists(dst) and md5(src) == md5(dst)
        ok &= same
        print(f"  {'OK  ' if same else 'DIFF'} {f}")

    import mujoco
    import gymnasium as gym
    if hasattr(gym, "register_envs"):
        gym.register_envs(gymnasium_robotics)
    env = gym.make("FetchReach-v4")
    model = env.unwrapped.model
    names = [mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_GEOM, i) or "" for i in range(model.ngeom)]
    bodies = [mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_BODY, i) or "" for i in range(model.nbody)]
    print(f"  loaded model: {model.ngeom} geoms, {model.nbody} bodies")
    orig = os.path.join(target, "reach.xml.orig")
    if os.path.exists(orig):
        m0 = mujoco.MjModel.from_xml_path(orig)
        print(f"  original reach.xml: {m0.ngeom} geoms, {m0.nbody} bodies "
              f"-> {model.ngeom - m0.ngeom} extra geoms in the modified model")
    wall_like = [n for n in names + bodies if any(k in n.lower() for k in ("wall", "glass"))]
    print(f"  wall objects (glass): {wall_like}")
    if not {"glass_geom", "glass_geom2"} <= set(names):
        ok = False
        print("  ERROR: glass_geom / glass_geom2 missing - the walls are NOT in the loaded model")
    env.close()
    print("Walls installed." if ok else "Some files differ - run without --check.")
    sys.exit(0 if ok else 1)


if __name__ == "__main__":
    main()

import numpy as np
from scipy.spatial.transform import Rotation as Rot

def test_random_frame_transform():
    # Random rotation (SO(3))
    R = Rot.random().as_matrix()
    R_inv = R.T  # inverse of rotation

#     R = np.array([
#     [0, 1, 0],
#     [0, 0, 1],
#     [1, 0, 0]
# ])

    # Random 3D vector in [-1, 1]
    x = np.random.uniform(-1.0, 1.0, size=3)

    # Transform to rotated frame
    x_rot = R @ x

    # Transform back (sanity check)
    x_recovered = R_inv @ x_rot

    print("Original vector (world frame):")
    print(x)

    print("\nRotation matrix R:")
    print(R)

    print("\nTransformed vector (latent frame):")
    print(x_rot)

    print("\nRecovered vector (back to world frame):")
    print(x_recovered)

    print("\nReconstruction error:")
    print(np.linalg.norm(x - x_recovered))


if __name__ == "__main__":
    test_random_frame_transform()
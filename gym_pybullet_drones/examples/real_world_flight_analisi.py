import os
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from scipy.spatial.transform import Rotation as R


CSV_PATH = os.path.join(
    os.path.dirname(__file__), "..", "assets", "flight_log_20251209_190913.csv"
)


TIME_COL = "time"
DES_POS_COL = "des_pos"
DES_VEL_COL = "des_vel"
CUR_POS_COL = "curr_pos"
CUR_VEL_COL = "curr_vel"
CUR_QUAT_COL = "cur_quat"


def parse_vec_column(series, expected_len):
    """
    Parse a pandas Series whose entries are strings like "[a b c]"
    into an (N, expected_len) float numpy array.
    """
    out = []
    for s in series:
        if isinstance(s, str):
            s = s.strip()
            if len(s) == 0:
                arr = np.zeros(expected_len)
            else:

                if s[0] == "[" and s[-1] == "]":
                    s = s[1:-1]
                parts = s.replace(",", " ").split()
                arr = np.array(parts, dtype=float)
        else:

            arr = np.array(s, dtype=float)

        if arr.size != expected_len:
            raise ValueError(
                f"Expected length {expected_len} but got {arr.size} " f"for entry '{s}'"
            )
        out.append(arr)

    return np.vstack(out)


def main():

    df = pd.read_csv(CSV_PATH)
    df.columns = df.columns.str.strip()

    time = df[TIME_COL].values

    des_pos = parse_vec_column(df[DES_POS_COL], 3)
    des_vel = parse_vec_column(df[DES_VEL_COL], 3)
    cur_pos = parse_vec_column(df[CUR_POS_COL], 3)
    cur_vel = parse_vec_column(df[CUR_VEL_COL], 3)
    cur_quat = parse_vec_column(df[CUR_QUAT_COL], 4)

    rot = R.from_quat(cur_quat)
    euler = rot.as_euler("xyz", degrees=False)
    roll, pitch, yaw = euler.T

    roll_dot = np.gradient(roll, time)
    pitch_dot = np.gradient(pitch, time)
    yaw_dot = np.gradient(yaw, time)
    ang_vel = np.stack([roll_dot, pitch_dot, yaw_dot], axis=1)

    pos_err = des_pos - cur_pos
    vel_err = des_vel - cur_vel

    rmse_pos = np.sqrt(np.mean(pos_err**2, axis=0))
    rmse_vel = np.sqrt(np.mean(vel_err**2, axis=0))

    print("=== RMSE (position) [x, y, z] ===")
    print(rmse_pos)
    print("=== RMSE (velocity) [vx, vy, vz] ===")
    print(rmse_vel)

    fig, axes = plt.subplots(6, 2, figsize=(16, 12), sharex=True)
    fig.suptitle("Real-world trajectory tracking (desired vs actual)", fontsize=16)

    pos_labels = ["x", "y", "z"]
    for i in range(3):
        ax = axes[i, 0]
        ax.plot(time, cur_pos[:, i], "r", label="actual")
        ax.plot(time, des_pos[:, i], "g--", label="desired")
        ax.set_ylabel(f"{pos_labels[i]} [m]")
        ax.grid(True)
        if i == 0:
            ax.legend(loc="best")

    att = np.stack([roll, pitch, yaw], axis=1)
    att_labels = ["roll", "pitch", "yaw"]
    for i in range(3):
        ax = axes[i + 3, 0]
        ax.plot(time, att[:, i], "r", label="actual")

        ax.axhline(0.0, color="g", linestyle="--", label="desired" if i == 0 else None)
        ax.set_ylabel(f"{att_labels[i]} [rad]")
        ax.grid(True)
        if i == 0:
            ax.legend(loc="best")

    axes[-1, 0].set_xlabel("time [s]")

    vel_labels = ["vx", "vy", "vz"]
    for i in range(3):
        ax = axes[i, 1]
        ax.plot(time, cur_vel[:, i], "r", label="actual")
        ax.plot(time, des_vel[:, i], "g--", label="desired")
        ax.set_ylabel(f"{vel_labels[i]} [m/s]")
        ax.grid(True)
        if i == 0:
            ax.legend(loc="best")

    ang_labels = ["roll_dot", "pitch_dot", "yaw_dot"]
    for i in range(3):
        ax = axes[i + 3, 1]
        ax.plot(time, ang_vel[:, i], "r", label="actual")

        ax.axhline(0.0, color="g", linestyle="--", label="desired" if i == 0 else None)
        ax.set_ylabel(f"{ang_labels[i]} [rad/s]")
        ax.grid(True)
        if i == 0:
            ax.legend(loc="best")

    axes[-1, 1].set_xlabel("time [s]")

    plt.tight_layout(rect=[0, 0.03, 1, 0.95])
    plt.show()


if __name__ == "__main__":
    main()

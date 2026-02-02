import numpy as np


def circle(t, tf=15):
    """
    Generate the desired state of a drone following a circular trajectory.

    The function computes the drone’s position, velocity, and acceleration
    at a given time 't' while following a circular trajectory.

    Parameters:
        t (float): Current time (in seconds).
        tf (float): Total trajectory duration.

    Returns:
        desired_state (dict):
            - 'pos'   (np.ndarray, shape (3,)): Desired position [x, y, z].
            - 'vel'   (np.ndarray, shape (3,)): Desired velocity [vx, vy, vz].
            - 'acc'   (np.ndarray, shape (3,)): Desired acceleration [ax, ay, az].
            - 'jerk'  (np.ndarray, shape (3,)): Desired jerk (set to zero).
            - 'yaw'   (float): Desired yaw angle (set to zero).
            - 'yawdot' (float): Desired yaw rate (set to zero).
    """

    # Trajectory Configuration
    T_SEG = 5.0
    R = 1.0  # Radius
    ZD = 1.0  # Altitude for circle
    OMEGA = (2 * np.pi) / T_SEG

    # --------------------------------------------------------- Helper Functions -------------------------------------------------------------------

    def compute_coefficients(p0, v0, a0, pf, vf, af, T):
        """
        Computes the 6 coefficients (a0 to a5) for a 5th-order polynomial segment
        based on initial/final position, velocity, and acceleration constraints.

        Parameters:
            p0, v0, a0: Initial position, velocity, acceleration (at t=0)
            pf, vf, af: Final position, velocity, acceleration (at t=T)
            T: Duration of the segment

        Returns:
            np.ndarray: Array of 6 coefficients [a0, a1, a2, a3, a4, a5]
        """
        if T <= 0:
            return np.array([p0, 0, 0, 0, 0, 0])

        a = np.zeros(6)
        a[0] = p0
        a[1] = v0
        a[2] = a0 / 2.0

        T2, T3, T4, T5 = T**2, T**3, T**4, T**5

        # M_3 matrix for [a3, a4, a5]^T
        M = np.array(
            [[T3, T4, T5], [3 * T2, 4 * T3, 5 * T4], [6 * T, 12 * T2, 20 * T3]]
        )

        b = np.array(
            [
                pf - (a[0] + a[1] * T + a[2] * T2),
                vf - (a[1] + 2 * a[2] * T),
                af - (2 * a[2]),
            ]
        )

        # Solve for a3, a4, a5
        a[3:] = np.linalg.solve(M, b)
        return a

    def get_data(coeffs, t, t_start):
        """
        Evaluates the position, velocity, and acceleration at time t within a segment.
        """
        t_rel = t - t_start

        t_rel = np.clip(t_rel, 0.0, T_SEG)

        a0, a1, a2, a3, a4, a5 = coeffs

        pos = (
            a0
            + a1 * t_rel
            + a2 * t_rel**2
            + a3 * t_rel**3
            + a4 * t_rel**4
            + a5 * t_rel**5
        )

        vel = (
            a1
            + 2 * a2 * t_rel
            + 3 * a3 * t_rel**2
            + 4 * a4 * t_rel**3
            + 5 * a5 * t_rel**4
        )

        acc = 2 * a2 + 6 * a3 * t_rel + 12 * a4 * t_rel**2 + 20 * a5 * t_rel**3

        return pos, vel, acc

    # Ensure time is within bounds for the 15-second trajectory
    t = np.clip(t, 0.0, tf)

    # Phase 1: Transition (0 <= t <= 5), P0 = [0, 0, 0.5] --> Pf = [1, 0, 1]
    if t <= T_SEG:

        # Compute Coeffiecients for the Trajectory segments

        ## For smooth trajectory
        # COEFFS_X_P1 = compute_coefficients(
        #     p0=0, v0=0, a0=0, pf=1, vf=0, af=-(OMEGA**2), T=T_SEG
        # )
        # COEFFS_Y_P1 = compute_coefficients(
        #     p0=0, v0=0, a0=0, pf=0, vf=OMEGA, af=0, T=T_SEG
        # )

        # Trajectory that goes straight to the circle and back.
        COEFFS_X_P1 = compute_coefficients(p0=0, v0=0, a0=0, pf=1, vf=0, af=0, T=T_SEG)
        COEFFS_Y_P1 = compute_coefficients(p0=0, v0=0, a0=0, pf=0, vf=0, af=0, T=T_SEG)
        COEFFS_Z_P1 = compute_coefficients(
            p0=0.5, v0=0, a0=0, pf=1, vf=0, af=0, T=T_SEG
        )

        # Compute Desired States
        t_start = 0.0
        pos_x, vel_x, acc_x = get_data(COEFFS_X_P1, t, t_start)
        pos_y, vel_y, acc_y = get_data(COEFFS_Y_P1, t, t_start)
        pos_z, vel_z, acc_z = get_data(COEFFS_Z_P1, t, t_start)

    # Phase 2: Circular Motion (5 < t <= 10), Circular Motion
    elif t <= 2 * T_SEG:
        t_start = T_SEG
        t_rel = t - t_start

        angle = OMEGA * t_rel
        pos_x = R * np.cos(angle)
        pos_y = R * np.sin(angle)
        pos_z = ZD

        vel_x = -R * OMEGA * np.sin(angle)
        vel_y = R * OMEGA * np.cos(angle)
        vel_z = 0.0

        acc_x = -R * OMEGA**2 * np.cos(angle)
        acc_y = -R * OMEGA**2 * np.sin(angle)
        acc_z = 0.0

    # Phase 3: Return to Hover (10 < t <= 15), P0 = [1, 0, 1] --> Pf = [0, 0, 0.5]
    else:
        # Compute Coeffiecients for the Trajectory segments

        ## For smooth trajectory
        # COEFFS_X_P3 = compute_coefficients(
        #     p0=1, v0=0, a0=-(OMEGA**2), pf=0, vf=0, af=0, T=T_SEG
        # )
        # COEFFS_Y_P3 = compute_coefficients(
        #     p0=0, v0=OMEGA, a0=0, pf=0, vf=0, af=0, T=T_SEG
        # )

        # Trajectory that goes straight to the circle and back.
        COEFFS_X_P3 = compute_coefficients(p0=1, v0=0, a0=0, pf=0, vf=0, af=0, T=T_SEG)
        COEFFS_Y_P3 = compute_coefficients(p0=0, v0=0, a0=0, pf=0, vf=0, af=0, T=T_SEG)
        COEFFS_Z_P3 = compute_coefficients(
            p0=1, v0=0, a0=0, pf=0.5, vf=0, af=0, T=T_SEG
        )

        # Compute Desired States
        t_start = 2 * T_SEG
        pos_x, vel_x, acc_x = get_data(COEFFS_X_P3, t, t_start)
        pos_y, vel_y, acc_y = get_data(COEFFS_Y_P3, t, t_start)
        pos_z, vel_z, acc_z = get_data(COEFFS_Z_P3, t, t_start)

    pos = np.array([pos_x, pos_y, pos_z])
    vel = np.array([vel_x, vel_y, vel_z])
    acc = np.array([acc_x, acc_y, acc_z])

    # Ensure final state is the hover position
    if t >= tf:
        pos = np.array([0.0, 0.0, 0.5])
        vel = np.array([0.0, 0.0, 0.0])
        acc = np.array([0.0, 0.0, 0.0])

    desired_state = {
        "pos": pos,
        "vel": vel,
        "acc": acc,
        "jerk": np.array([0, 0, 0]),
        "yaw": 0.0,
        "yawdot": 0.0,
    }

    return desired_state

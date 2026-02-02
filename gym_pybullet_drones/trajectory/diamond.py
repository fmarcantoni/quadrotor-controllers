import numpy as np


def diamond(t, tfinal=8):
    """
    Generate the desired state of a drone following a diamond-shaped trajectory.

    The function computes the drone’s position, velocity, and acceleration at
    any given time 't' while following a diamond-shaped trajectory.

    Parameters:
        t (float): Current time (in seconds).
        tfinal (float): Total trajectory duration.

    Returns:
        desired_state (dict):
            - 'pos'   (np.ndarray, shape (3,)): Desired position [x, y, z].
            - 'vel'   (np.ndarray, shape (3,)): Desired velocity [vx, vy, vz].
            - 'acc'   (np.ndarray, shape (3,)): Desired acceleration [ax, ay, az].
            - 'jerk'  (np.ndarray, shape (3,)): Desired jerk (set to zero).
            - 'yaw'   (float): Desired yaw angle (set to zero).
            - 'yawdot' (float): Desired yaw rate (set to zero).
    """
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
        if T == 0:
            return np.array([p0, v0, a0 / 2.0, 0, 0, 0])

        T2, T3, T4, T5 = T**2, T**3, T**4, T**5

        M = np.array(
            [
                [1, 0, 0, 0, 0, 0],  # p(0) = a0
                [0, 1, 0, 0, 0, 0],  # v(0) = a1
                [0, 0, 2, 0, 0, 0],  # a(0) = 2*a2
                [1, T, T2, T3, T4, T5],  # p(T)
                [0, 1, 2 * T, 3 * T2, 4 * T3, 5 * T4],  # v(T)
                [0, 0, 2, 6 * T, 12 * T2, 20 * T3],  # a(T)
            ]
        )
        # Boundary vector b
        b = np.array([p0, v0, a0, pf, vf, af])

        # Solve for coefficients [a0, a1, a2, a3, a4, a5]
        a = np.linalg.solve(M, b)
        return a

    def get_data(t, T, coeffs):
        """
        Evaluates the position, velocity, and acceleration at time t within a segment.
        """
        # Clamp time t to the segment duration T to avoid issues at boundary
        t = max(0.0, min(t, T))

        a0, a1, a2, a3, a4, a5 = coeffs

        pos = a0 + a1 * t + a2 * t**2 + a3 * t**3 + a4 * t**4 + a5 * t**5
        vel = a1 + 2 * a2 * t + 3 * a3 * t**2 + 4 * a4 * t**3 + 5 * a5 * t**4
        acc = 2 * a2 + 6 * a3 * t + 12 * a4 * t**2 + 20 * a5 * t**3

        return pos, vel, acc

    # ------------------------------------------------------- Trajectory Definition ---------------------------------------------------
    U_CONST = 1.0 / np.sqrt(2)  # u = 1/sqrt(2) approx 0.707
    UX_FINAL = 1.0
    T_FINAL = 8.0
    T_STEP = T_FINAL / 4.0  # 2.0 seconds per segment

    # Waypoints for the Y-Z plane (y, z)
    # P = (x, y, z)
    WAYPOINTS = [
        (0.0, 0.0),  # P0 (t=0)
        (U_CONST, U_CONST),  # P1 (t=2)
        (0.0, 2 * U_CONST),  # P2 (t=4)
        (-U_CONST, U_CONST),  # P3 (t=6)
        (0.0, 0.0),  # P4 (t=8)
    ]

    # Cache for polynomial coefficients (calculated once on first call)
    COEFFICIENTS_CACHE = {}

    if COEFFICIENTS_CACHE:
        return

    # --- 1. X-Axis Trajectory (0 to UX_FINAL over T_FINAL) ---
    # Constraints: (p, v, a) at t=0 and t=T_FINAL
    x_coeffs = compute_coefficients(
        p0=0.0, v0=0.0, a0=0.0, pf=UX_FINAL, vf=0.0, af=0.0, T=T_FINAL
    )
    COEFFICIENTS_CACHE["x"] = x_coeffs

    # --- 2. Y-Z Segment Trajectories (4 segments, 2.0s each) ---
    y_coeffs = []
    z_coeffs = []

    # Assume v=0, a=0 at intermediate waypoints for smooth, stop-at-corner motion.
    v_segment = 0.0  # Velocity constraint at start/end of each segment
    a_segment = 0.0  # Acceleration constraint at start/end of each segment

    for i in range(4):
        # Current segment goes from waypoint i to waypoint i+1
        y0, z0 = WAYPOINTS[i]
        yf, zf = WAYPOINTS[i + 1]

        # Determine constraints for the current segment [t_start, t_end]
        # P0 (t=0): v=0, a=0. P4 (t=8): v=0, a=0. P1, P2, P3: v=0, a=0 (smooth corners).

        # Y-Coeffs
        y_c = compute_coefficients(
            y0, v_segment, a_segment, yf, v_segment, a_segment, T_STEP
        )
        y_coeffs.append(y_c)

        # Z-Coeffs
        z_c = compute_coefficients(
            z0, v_segment, a_segment, zf, v_segment, a_segment, T_STEP
        )
        z_coeffs.append(z_c)

    COEFFICIENTS_CACHE["y"] = y_coeffs
    COEFFICIENTS_CACHE["z"] = z_coeffs

    # Handle time before or after the trajectory
    if t < 0:
        t = 0.0

    if t > tfinal:
        pos = np.array([UX_FINAL, 0.0, 0.0])
        vel = np.array([0.0, 0.0, 0.0])
        acc = np.array([0.0, 0.0, 0.0])
    else:
        # --- X-Axis Calculation ---
        # X uses a single polynomial over the entire duration (0 to tfinal)
        x_pos, x_vel, x_acc = get_data(t, T_FINAL, COEFFICIENTS_CACHE["x"])

        # --- Y-Z Axis Calculation (Segmented) ---
        segment_index = int(t // T_STEP)

        # Ensure index is within [0, 3]
        segment_index = min(segment_index, 3)

        # Local time within the current segment [0, T_SEG]
        t_local = t - segment_index * T_STEP

        # Get coefficients for the current segment
        y_coeffs_seg = COEFFICIENTS_CACHE["y"][segment_index]
        z_coeffs_seg = COEFFICIENTS_CACHE["z"][segment_index]

        # Evaluate Y and Z
        y_pos, y_vel, y_acc = get_data(t_local, T_STEP, y_coeffs_seg)
        z_pos, z_vel, z_acc = get_data(t_local, T_STEP, z_coeffs_seg)

        # Assemble results
        pos = np.array([x_pos, y_pos, z_pos])
        vel = np.array([x_vel, y_vel, z_vel])
        acc = np.array([x_acc, y_acc, z_acc])

    desired_state = {
        "pos": pos,
        "vel": vel,
        "acc": acc,
        "jerk": np.array([0, 0, 0]),
        "yaw": 0,
        "yawdot": 0,
    }

    return desired_state

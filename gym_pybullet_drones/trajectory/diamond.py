import numpy as np
from gym_pybullet_drones.trajectory import polynomial_trajectory as poly_traj

def diamond(t, tf=8):
    """
    Generate the desired state of a drone following a diamond-shaped trajectory.

    The function computes the drone's position, velocity, and acceleration at
    any given time 't' while following a diamond-shaped trajectory with smoothed corners.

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
    u, ux, tseg = 1.0/np.sqrt(2), 1.0, tf/4
    zeros = np.zeros(3)

    vertex = lambda i: [
        (0.0, 0.0),
        (  u,   u),
        (0.0, 2*u),
        ( -u,   u),
        (0.0, 0.0)
    ][i]

    make_pos = lambda y, z: np.array([0.0, y, z])

    corner_vel_factor = 0.3

    match t:
        case t if 0 <= t < tseg:
            seg_idx = 0
            t_local = t

        case t if tseg <= t < 2 * tseg:
            seg_idx = 1
            t_local = t - tseg

        case t if 2 * tseg <= t < 3 * tseg:
            seg_idx = 2
            t_local = t - 2 * tseg

        case t if 3 * tseg <= t <= tf:
            seg_idx = 3
            t_local = t - 3 * tseg

        case _:
            return {
                'pos': np.array([ux, 0, 0]),
                'vel': zeros, 'acc': zeros, 'jerk': zeros,
                'yaw': 0.0, 'yawdot': 0.0
            }

    p0_yz = make_pos(*vertex(seg_idx))
    pf_yz = make_pos(*vertex(seg_idx + 1))

    delta_yz = pf_yz - p0_yz
    edge_length = np.linalg.norm(delta_yz)

    if edge_length > 0:
        v0_yz = corner_vel_factor * delta_yz / tseg
        vf_yz = corner_vel_factor * delta_yz / tseg
    else:
        v0_yz = zeros
        vf_yz = zeros

    coeffs_yz = poly_traj.solve_polynomial_trajectory_3d(0, tseg, p0_yz, v0_yz, zeros, pf_yz, vf_yz, zeros)
    pos_yz, vel_yz, acc_yz = poly_traj.evaluate_polynomial_3d(coeffs_yz, t_local)

    coeffs_x = poly_traj.solve_polynomial_coefficients(0, tf, 0, 0, 0, ux, 0, 0)
    x, vx, ax = poly_traj.evaluate_polynomial(coeffs_x, t)

    return {
        'pos': np.array([x, pos_yz[1], pos_yz[2]]),
        'vel': np.array([vx, vel_yz[1], vel_yz[2]]),
        'acc': np.array([ax, acc_yz[1], acc_yz[2]]),
        'jerk': zeros,
        'yaw': 0.0,
        'yawdot': 0.0
    }
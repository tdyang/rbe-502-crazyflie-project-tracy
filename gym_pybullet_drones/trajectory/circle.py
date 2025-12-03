import numpy as np
from gym_pybullet_drones.trajectory import polynomial_trajectory as poly_traj

def circular_trajectory(t_local, R=1.0, z_d=1.0, duration=5.0):
    """
    Compute position, velocity, and acceleration for circular motion.

    The circle is in the xy-plane at altitude z_d.
    Starting point is at (R, 0, z_d) when t_local = 0.

    Parameters:
        t_local (float): Local time within the circular phase (0 to duration)
        R (float): Radius of the circle (default: 1.0 m)
        z_d (float): Desired altitude (default: 1.0 m)
        duration (float): Duration of one complete circle (default: 5.0 s)

    Returns:
        pos (np.ndarray): Position [x, y, z]
        vel (np.ndarray): Velocity [vx, vy, vz]
        acc (np.ndarray): Acceleration [ax, ay, az]
    """
    omega = 2 * np.pi / duration

    x = R * np.cos(omega * t_local)
    y = R * np.sin(omega * t_local)
    z = z_d
    pos = np.array([x, y, z])

    vx = -R * omega * np.sin(omega * t_local)
    vy = R * omega * np.cos(omega * t_local)
    vz = 0.0
    vel = np.array([vx, vy, vz])

    ax = -R * omega**2 * np.cos(omega * t_local)
    ay = -R * omega**2 * np.sin(omega * t_local)
    az = 0.0
    acc = np.array([ax, ay, az])

    return pos, vel, acc

def circle(t, tf=15):
    """
    Generate the desired state of a drone following a circular trajectory.

    The trajectory has three phases:
    - Phase 1 : Transition from hover [0,0,0.5] to circle start [1,0,1]
    - Phase 2 : Circular motion at radius R=1m, altitude z=1m
    - Phase 3 : Return to hover [0,0,0.5]

    Parameters:
        t (float): Current time (in seconds).
        tf (float): Total trajectory duration (unused, kept for API compatibility).

    Returns:
        desired_state (dict):
            - 'pos'   (np.ndarray, shape (3,)): Desired position [x, y, z].
            - 'vel'   (np.ndarray, shape (3,)): Desired velocity [vx, vy, vz].
            - 'acc'   (np.ndarray, shape (3,)): Desired acceleration [ax, ay, az].
            - 'jerk'  (np.ndarray, shape (3,)): Desired jerk (set to zero).
            - 'yaw'   (float): Desired yaw angle (set to zero).
            - 'yawdot' (float): Desired yaw rate (set to zero).
    """
    R = 1.0
    z_d = 1.0
    hover_pos = np.array([0.0, 0.0, 0.5])
    zeros = np.zeros(3)
    
    t_trans = tf * 0.2
    circle_dur = tf * 0.6

    if circle_dur <= 0: circle_dur = 1e-3

    t0 = 0.0
    t1 = t_trans
    t2 = t1 + circle_dur
    t3 = tf
    
    p_start, v_start, a_start = circular_trajectory(0.0,        R, z_d, circle_dur)
    p_end,   v_end,   a_end   = circular_trajectory(circle_dur, R, z_d, circle_dur)

    match t:
        case t if t0 <= t < t1:  # transition to circle
            pf, vf, af = circular_trajectory(0.0, R, z_d, circle_dur)
            coeffs = poly_traj.solve_polynomial_trajectory_3d(
                t0,        t1,
                hover_pos, zeros, zeros,
                p_start,   v_start, a_start
            )
            pos, vel, acc = poly_traj.evaluate_polynomial_3d(coeffs, t)

        case t if t1 <= t < t2:  # circular motion
            t_local = t - t1
            pos, vel, acc = circular_trajectory(t_local, R, z_d, circle_dur)

        case t if t2 <= t <= t3:  # return to hover
            p0, v0, a0 = circular_trajectory(circle_dur, R, z_d, circle_dur)
            coeffs = poly_traj.solve_polynomial_trajectory_3d(
                t2,        t3,
                p_end,     v_end, a_end,
                hover_pos, zeros, zeros
            )
            pos, vel, acc = poly_traj.evaluate_polynomial_3d(coeffs, t)

        case _:
            pos, vel, acc = hover_pos, zeros, zeros

    return {
        'pos': pos,
        'vel': vel,
        'acc': acc,
        'jerk': zeros,
        'yaw': 0.0,
        'yawdot': 0.0
    }
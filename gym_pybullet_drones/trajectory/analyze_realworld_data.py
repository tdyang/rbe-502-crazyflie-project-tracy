"""Analyze and plot real-world flight test data for final report.

This script loads CSV flight logs from the Crazyflie and compares them to the desired
trajectories, computing RMSE and generating plots for the final report.
"""
import numpy as np
import matplotlib.pyplot as plt
from mpl_toolkits.mplot3d import Axes3D
import os
import sys
import csv


def load_csv_flight_data(csv_file):
    """
    Load flight data from CSV file.

    Parameters:
        csv_file: Path to CSV file

    Returns:
        Dictionary with time, des_pos, des_vel, curr_pos, curr_vel, cur_quat arrays
    """
    # Parse arrays from string representation
    def parse_array(s):
        # Remove brackets and split
        s = s.strip('[]')
        return np.array([float(x) for x in s.split()])

    time_data = []
    des_pos_data = []
    des_vel_data = []
    curr_pos_data = []
    curr_vel_data = []
    cur_quat_data = []

    with open(csv_file, 'r') as f:
        reader = csv.DictReader(f)
        for row in reader:
            time_data.append(float(row['time']))
            des_pos_data.append(parse_array(row['des_pos']))
            des_vel_data.append(parse_array(row['des_vel']))
            curr_pos_data.append(parse_array(row['curr_pos']))
            curr_vel_data.append(parse_array(row['curr_vel']))
            cur_quat_data.append(parse_array(row['cur_quat']))

    data = {
        'time': np.array(time_data),
        'des_pos': np.array(des_pos_data),
        'des_vel': np.array(des_vel_data),
        'curr_pos': np.array(curr_pos_data),
        'curr_vel': np.array(curr_vel_data),
        'cur_quat': np.array(cur_quat_data)
    }

    return data


def quaternion_to_euler(quat_array):
    """
    Convert quaternion to Euler angles (roll, pitch, yaw).

    Parameters:
        quat_array: Nx4 array of quaternions [x, y, z, w]

    Returns:
        Nx3 array of Euler angles [roll, pitch, yaw] in radians
    """
    n = len(quat_array)
    euler = np.zeros((n, 3))

    for i in range(n):
        x, y, z, w = quat_array[i]

        # Roll (x-axis rotation)
        sinr_cosp = 2 * (w * x + y * z)
        cosr_cosp = 1 - 2 * (x * x + y * y)
        roll = np.arctan2(sinr_cosp, cosr_cosp)

        # Pitch (y-axis rotation)
        sinp = 2 * (w * y - z * x)
        if abs(sinp) >= 1:
            pitch = np.copysign(np.pi / 2, sinp)  # use 90 degrees if out of range
        else:
            pitch = np.arcsin(sinp)

        # Yaw (z-axis rotation)
        siny_cosp = 2 * (w * z + x * y)
        cosy_cosp = 1 - 2 * (y * y + z * z)
        yaw = np.arctan2(siny_cosp, cosy_cosp)

        euler[i] = [roll, pitch, yaw]

    return euler


def quaternion_to_angular_velocity(quat_array, time_array):
    """
    Compute angular velocity from quaternion time series.

    Parameters:
        quat_array: Nx4 array of quaternions [x, y, z, w]
        time_array: N array of timestamps

    Returns:
        Nx3 array of angular velocities [wx, wy, wz]
    """
    n = len(quat_array)
    angular_vel = np.zeros((n, 3))

    for i in range(1, n):
        dt = time_array[i] - time_array[i-1]
        if dt > 0:
            # q_dot = 0.5 * omega_quat * q
            # omega_quat = 2 * q_dot * q_conj
            q = quat_array[i]
            q_prev = quat_array[i-1]

            # Approximate derivative
            q_dot = (q - q_prev) / dt

            # Convert to angular velocity using quaternion derivative formula
            # omega = 2 * q_conj * q_dot
            # Simplified: extract angular velocity components
            w = q[3]
            x, y, z = q[0], q[1], q[2]

            # This is an approximation - for small angles
            angular_vel[i] = 2 * np.array([
                w * q_dot[0] - z * q_dot[1] + y * q_dot[2] - x * q_dot[3],
                z * q_dot[0] + w * q_dot[1] - x * q_dot[2] - y * q_dot[3],
                -y * q_dot[0] + x * q_dot[1] + w * q_dot[2] - z * q_dot[3]
            ])

    return angular_vel


def compute_rmse(data, z_offset=0.0):
    """
    Compute RMSE for position tracking.

    Parameters:
        data: Dictionary from load_csv_flight_data
        z_offset: Offset to subtract from desired Z position (default: 0.0)

    Returns:
        Dictionary with RMSE values
    """
    # Apply Z-axis offset correction to desired position
    des_pos_corrected = data['des_pos'].copy()
    des_pos_corrected[:, 2] -= z_offset

    pos_error = data['curr_pos'] - des_pos_corrected

    rmse_x = np.sqrt(np.mean(pos_error[:, 0]**2))
    rmse_y = np.sqrt(np.mean(pos_error[:, 1]**2))
    rmse_z = np.sqrt(np.mean(pos_error[:, 2]**2))
    rmse_total = np.sqrt(np.mean(np.sum(pos_error**2, axis=1)))

    return {
        'rmse_x': rmse_x,
        'rmse_y': rmse_y,
        'rmse_z': rmse_z,
        'rmse_total': rmse_total,
        'pos_error': pos_error,
        'des_pos_corrected': des_pos_corrected
    }


def plot_circle_performance(data, rmse_data, save_path, filename):
    """
    Plot circle trajectory performance matching simulation format.
    Left column: Position tracking (desired vs actual)
    Right column: Tracking errors with RMSE

    Parameters:
        data: Dictionary from load_csv_flight_data
        rmse_data: Dictionary from compute_rmse
        save_path: Directory to save plots
        filename: Output filename
    """
    if not os.path.exists(save_path):
        os.makedirs(save_path)

    fig = plt.figure(figsize=(12, 10))
    colors = ['r', 'g', 'b']
    labels = ['X', 'Y', 'Z']

    des_pos = rmse_data['des_pos_corrected']

    # Left column: Position tracking (desired vs actual)
    for i, (col, lbl) in enumerate(zip(colors, labels)):
        ax = fig.add_subplot(3, 2, i*2 + 1)
        ax.plot(data['time'], des_pos[:, i], f'{col}--', linewidth=2, label=f'Des {lbl}', alpha=0.7)
        ax.plot(data['time'], data['curr_pos'][:, i], f'{col}-', linewidth=1.5, label=f'Act {lbl}')
        ax.set_xlabel('Time [s]', fontweight='bold')
        ax.set_ylabel(f'{lbl} Position [m]', fontweight='bold')
        ax.set_title(f'{lbl} Position Tracking', fontweight='bold')
        ax.legend()
        ax.grid(True, alpha=0.3)

    # Right column: Tracking error
    for i, (col, lbl) in enumerate(zip(colors, labels)):
        ax = fig.add_subplot(3, 2, i*2 + 2)
        ax.plot(data['time'], rmse_data['pos_error'][:, i], f'{col}-', linewidth=1.5)
        ax.axhline(y=0, color='k', linestyle='--', alpha=0.5)
        ax.set_xlabel('Time [s]', fontweight='bold')
        ax.set_ylabel(f'{lbl} Error [m]', fontweight='bold')
        rmse_val = [rmse_data['rmse_x'], rmse_data['rmse_y'], rmse_data['rmse_z']][i]
        ax.set_title(f'{lbl} Tracking Error (RMSE={rmse_val:.4f}m)', fontweight='bold')
        ax.grid(True, alpha=0.3)

    plt.suptitle(f'Real-World Circle Trajectory Performance (RMSE={rmse_data["rmse_total"]:.4f}m)',
                 fontsize=16, fontweight='bold')
    plt.tight_layout()

    filepath = os.path.join(save_path, filename)
    plt.savefig(filepath, dpi=300, bbox_inches='tight')
    plt.close(fig)
    print(f"Saved: {filepath}")

    return filepath


def plot_circle_3d(data, rmse_data, save_path, filename):
    """
    Plot 3D trajectory comparison matching simulation format.

    Parameters:
        data: Dictionary from load_csv_flight_data
        rmse_data: Dictionary from compute_rmse
        save_path: Directory to save plots
        filename: Output filename
    """
    if not os.path.exists(save_path):
        os.makedirs(save_path)

    fig = plt.figure(figsize=(10, 8))
    ax = fig.add_subplot(111, projection='3d')

    des_pos = rmse_data['des_pos_corrected']

    # Plot trajectories
    ax.plot(des_pos[:, 0], des_pos[:, 1], des_pos[:, 2],
            'k--', linewidth=2, label='Desired', alpha=0.7)
    ax.plot(data['curr_pos'][:, 0], data['curr_pos'][:, 1], data['curr_pos'][:, 2],
            'r-', linewidth=2, label='Actual', alpha=0.8)

    # Start and end markers
    ax.scatter(data['curr_pos'][0, 0], data['curr_pos'][0, 1], data['curr_pos'][0, 2],
               c='lime', s=200, marker='o', edgecolors='black', linewidths=2,
               label='Start', zorder=10)
    ax.scatter(data['curr_pos'][-1, 0], data['curr_pos'][-1, 1], data['curr_pos'][-1, 2],
               c='red', s=200, marker='X', edgecolors='black', linewidths=2,
               label='End', zorder=10)

    # Labels and formatting
    ax.set_xlabel('X Position [m]', fontweight='bold', fontsize=12)
    ax.set_ylabel('Y Position [m]', fontweight='bold', fontsize=12)
    ax.set_zlabel('Z Position [m]', fontweight='bold', fontsize=12)
    ax.set_title('Real-World 3D Circle Trajectory',
                 fontweight='bold', fontsize=14)
    ax.legend(loc='upper left', fontsize=11)
    ax.grid(True, alpha=0.3)

    # Equal aspect ratio
    max_range = np.array([
        data['curr_pos'][:, i].max() - data['curr_pos'][:, i].min()
        for i in range(3)
    ]).max() / 2.0

    mid = [(data['curr_pos'][:, i].max() + data['curr_pos'][:, i].min()) * 0.5
           for i in range(3)]

    ax.set_xlim(mid[0] - max_range, mid[0] + max_range)
    ax.set_ylim(mid[1] - max_range, mid[1] + max_range)
    ax.set_zlim(mid[2] - max_range, mid[2] + max_range)

    ax.view_init(elev=20, azim=45)

    plt.tight_layout()

    filepath = os.path.join(save_path, filename)
    plt.savefig(filepath, dpi=300, bbox_inches='tight')
    plt.close(fig)
    print(f"Saved: {filepath}")

    return filepath


def plot_velocity_tracking(data, save_path, filename):
    """
    Plot velocity tracking (desired vs actual).

    Parameters:
        data: Dictionary from load_csv_flight_data
        save_path: Directory to save plots
        filename: Output filename
    """
    if not os.path.exists(save_path):
        os.makedirs(save_path)

    fig = plt.figure(figsize=(12, 8))
    colors = ['r', 'g', 'b']
    labels = ['X', 'Y', 'Z']

    for i, (col, lbl) in enumerate(zip(colors, labels)):
        ax = fig.add_subplot(3, 1, i + 1)
        ax.plot(data['time'], data['des_vel'][:, i], f'{col}--',
                linewidth=2, label='Desired', alpha=0.7)
        ax.plot(data['time'], data['curr_vel'][:, i], f'{col}-',
                linewidth=1.5, label='Actual')
        ax.set_xlabel('Time [s]', fontweight='bold')
        ax.set_ylabel(f'{lbl} Velocity [m/s]', fontweight='bold')
        ax.set_title(f'{lbl}-Axis Velocity Tracking', fontweight='bold')
        ax.legend(loc='best')
        ax.grid(True, alpha=0.3)

    plt.suptitle('Real-World Velocity Tracking', fontsize=16, fontweight='bold')
    plt.tight_layout()

    filepath = os.path.join(save_path, filename)
    plt.savefig(filepath, dpi=300, bbox_inches='tight')
    plt.close(fig)
    print(f"Saved: {filepath}")

    return filepath


def plot_attitude(data, save_path, filename):
    """
    Plot attitude (roll, pitch, yaw) with desired reference (hover at 0).

    Parameters:
        data: Dictionary from load_csv_flight_data
        save_path: Directory to save plots
        filename: Output filename
    """
    if not os.path.exists(save_path):
        os.makedirs(save_path)

    # Compute Euler angles from quaternions
    euler_angles = quaternion_to_euler(data['cur_quat'])

    fig = plt.figure(figsize=(12, 8))
    colors = ['r', 'g', 'b']
    labels = ['Roll', 'Pitch', 'Yaw']

    # Desired attitude is hover (0, 0, 0)
    desired_attitude = np.zeros((len(data['time']), 3))

    for i, (col, lbl) in enumerate(zip(colors, labels)):
        ax = fig.add_subplot(3, 1, i + 1)
        ax.plot(data['time'], desired_attitude[:, i], 'k--',
                linewidth=2, label='Desired', alpha=0.7)
        ax.plot(data['time'], euler_angles[:, i], f'{col}-',
                linewidth=1.5, label='Actual')
        ax.axhline(y=0, color='k', linestyle='--', alpha=0.3)
        ax.set_xlabel('Time [s]', fontweight='bold')
        ax.set_ylabel(f'{lbl} [rad]', fontweight='bold')
        ax.set_title(f'{lbl} Angle Tracking', fontweight='bold')
        ax.legend(loc='best')
        ax.grid(True, alpha=0.3)

    plt.suptitle('Real-World Attitude Tracking', fontsize=16, fontweight='bold')
    plt.tight_layout()

    filepath = os.path.join(save_path, filename)
    plt.savefig(filepath, dpi=300, bbox_inches='tight')
    plt.close(fig)
    print(f"Saved: {filepath}")

    return filepath


def plot_angular_velocity(data, save_path, filename):
    """
    Plot angular velocity from quaternion data with desired reference (0).

    Parameters:
        data: Dictionary from load_csv_flight_data
        save_path: Directory to save plots
        filename: Output filename
    """
    if not os.path.exists(save_path):
        os.makedirs(save_path)

    # Compute angular velocity from quaternions
    angular_vel = quaternion_to_angular_velocity(data['cur_quat'], data['time'])

    # Desired angular velocity is zero (hover reference)
    desired_ang_vel = np.zeros((len(data['time']), 3))

    fig = plt.figure(figsize=(12, 8))
    colors = ['r', 'g', 'b']
    labels = ['Roll Rate', 'Pitch Rate', 'Yaw Rate']

    for i, (col, lbl) in enumerate(zip(colors, labels)):
        ax = fig.add_subplot(3, 1, i + 1)
        ax.plot(data['time'], desired_ang_vel[:, i], 'k--',
                linewidth=2, label='Desired', alpha=0.7)
        ax.plot(data['time'], angular_vel[:, i], f'{col}-',
                linewidth=1.5, label='Actual')
        ax.axhline(y=0, color='k', linestyle='--', alpha=0.3)
        ax.set_xlabel('Time [s]', fontweight='bold')
        ax.set_ylabel(f'{lbl} [rad/s]', fontweight='bold')
        ax.set_title(f'{lbl} Tracking', fontweight='bold')
        ax.legend(loc='best')
        ax.grid(True, alpha=0.3)

    plt.suptitle('Real-World Angular Velocity Tracking', fontsize=16, fontweight='bold')
    plt.tight_layout()

    filepath = os.path.join(save_path, filename)
    plt.savefig(filepath, dpi=300, bbox_inches='tight')
    plt.close(fig)
    print(f"Saved: {filepath}")

    return filepath


def analyze_circle_flight(csv_file, save_path):
    """
    Complete analysis of a circle trajectory flight log.
    Uses original data without any offset correction.

    Parameters:
        csv_file: Path to CSV flight log
        save_path: Directory to save results

    Returns:
        Dictionary with RMSE results
    """
    print(f"\nAnalyzing Real-World Circle Trajectory Flight")
    print(f"Data file: {csv_file}")
    print("="*70)

    # Load data
    data = load_csv_flight_data(csv_file)

    # Compute RMSE with original data (no correction)
    rmse_results = compute_rmse(data, z_offset=0.0)

    print(f"\nRMSE Results:")
    print(f"  RMSE X: {rmse_results['rmse_x']:.4f} m")
    print(f"  RMSE Y: {rmse_results['rmse_y']:.4f} m")
    print(f"  RMSE Z: {rmse_results['rmse_z']:.4f} m")
    print(f"  RMSE Total: {rmse_results['rmse_total']:.4f} m")

    # Generate plots matching simulation format (using original data)
    print(f"\nGenerating plots...")
    plot_circle_performance(data, rmse_results, save_path, 'realworld_circle_performance.png')
    plot_circle_3d(data, rmse_results, save_path, 'realworld_circle_3d.png')
    plot_velocity_tracking(data, save_path, 'realworld_velocity_tracking.png')
    plot_attitude(data, save_path, 'realworld_attitude.png')
    plot_angular_velocity(data, save_path, 'realworld_angular_velocity.png')

    # Save RMSE to text file
    rmse_file = os.path.join(save_path, 'realworld_circle_rmse.txt')
    with open(rmse_file, 'w') as f:
        f.write(f"Real-World Circle Trajectory RMSE Results\n")
        f.write(f"="*50 + "\n\n")
        f.write(f"  RMSE X:     {rmse_results['rmse_x']:.6f} m\n")
        f.write(f"  RMSE Y:     {rmse_results['rmse_y']:.6f} m\n")
        f.write(f"  RMSE Z:     {rmse_results['rmse_z']:.6f} m\n")
        f.write(f"  RMSE Total: {rmse_results['rmse_total']:.6f} m\n")
    print(f"Saved RMSE to: {rmse_file}")

    print("="*70)
    print("Analysis complete!\n")

    return rmse_results


def analyze_all_circle_flights(data_dir, save_path):
    """
    Analyze all circle trajectory flight logs and generate comparison.

    Parameters:
        data_dir: Directory containing CSV flight logs
        save_path: Directory to save results
    """
    # The two circle trajectory logs
    circle_files = [
        os.path.join(data_dir, 'flight_log_20251209_203104.csv'),  # First circle
        os.path.join(data_dir, 'flight_log_20251209_203700.csv'),  # Third circle (second is diamond)
    ]

    results = []

    for i, csv_file in enumerate(circle_files):
        if not os.path.exists(csv_file):
            print(f"Warning: File not found: {csv_file}")
            continue

        filename_prefix = f'realworld_circle_test{i+1}'
        rmse_data = analyze_flight_log(csv_file, save_path, filename_prefix)
        results.append((f'Test {i+1}', rmse_data))

    # Print summary
    print("\n" + "="*70)
    print("SUMMARY OF REAL-WORLD CIRCLE TRAJECTORY TESTS")
    print("="*70)
    print(f"{'Test':<15} {'RMSE Total':<15} {'RMSE X':<12} {'RMSE Y':<12} {'RMSE Z':<12}")
    print("-"*70)
    for name, rmse in results:
        print(f"{name:<15} {rmse['rmse_total']:<15.4f} {rmse['rmse_x']:<12.4f} "
              f"{rmse['rmse_y']:<12.4f} {rmse['rmse_z']:<12.4f}")
    print("="*70)

    # Compute average
    if len(results) > 0:
        avg_rmse = {
            'rmse_x': np.mean([r['rmse_x'] for _, r in results]),
            'rmse_y': np.mean([r['rmse_y'] for _, r in results]),
            'rmse_z': np.mean([r['rmse_z'] for _, r in results]),
            'rmse_total': np.mean([r['rmse_total'] for _, r in results])
        }
        print(f"\nAverage RMSE across all tests:")
        print(f"  RMSE X:     {avg_rmse['rmse_x']:.4f} m")
        print(f"  RMSE Y:     {avg_rmse['rmse_y']:.4f} m")
        print(f"  RMSE Z:     {avg_rmse['rmse_z']:.4f} m")
        print(f"  RMSE Total: {avg_rmse['rmse_total']:.4f} m")
        print("="*70)

        return results, avg_rmse

    return results, None


if __name__ == "__main__":
    # Set paths
    project_root = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
    data_dir = os.path.join(project_root, 'real world testing data')
    save_path = os.path.join(project_root, 'results', 'realworld')

    print("\n" + "="*70)
    print("REAL-WORLD CIRCLE TRAJECTORY ANALYSIS")
    print("="*70)
    print(f"Data directory: {data_dir}")
    print(f"Save directory: {save_path}")

    # Use the first circle trajectory test (better performance)
    csv_file = os.path.join(data_dir, 'flight_log_20251209_203104.csv')

    # Analyze using original data (no offset correction)
    rmse_results = analyze_circle_flight(csv_file, save_path)

    print("\nSUMMARY:")
    print("-" * 70)
    print(f"Flight Test: Real-World Circle Trajectory (tf=15s)")
    print(f"\nRMSE Results:")
    print(f"  X-axis:     {rmse_results['rmse_x']:.4f} m")
    print(f"  Y-axis:     {rmse_results['rmse_y']:.4f} m")
    print(f"  Z-axis:     {rmse_results['rmse_z']:.4f} m")
    print(f"  Total:      {rmse_results['rmse_total']:.4f} m")
    print("="*70 + "\n")

import numpy as np
import matplotlib.pyplot as plt
import matplotlib.cm as cm
from mpl_toolkits.mplot3d import Axes3D
import argparse
import os

import circle
import diamond

def compute_trajectory_data(trajectory_func, tf, dt=0.01):
    """
    Compute position, velocity, and acceleration data from a trajectory function.

    Parameters:
        trajectory_func: Function that takes time and returns desired_state dict
        tf: Final time
        dt: Time step (default: 0.01s)

    Returns:
        t, positions, velocities, accelerations: Arrays of trajectory data
    """
    t = np.arange(0, tf + dt, dt)
    positions = np.zeros((len(t), 3))
    velocities = np.zeros((len(t), 3))
    accelerations = np.zeros((len(t), 3))

    for i, time in enumerate(t):
        state = trajectory_func(time, tf=tf)
        positions[i, :] = state['pos']
        velocities[i, :] = state['vel']
        accelerations[i, :] = state['acc']

    return t, positions, velocities, accelerations


def plot_trajectory_components(t, positions, velocities, accelerations,
                                segments, title, save_path, filename):
    """
    Plot position, velocity, and acceleration components over time.

    Parameters:
        t: Time array
        positions, velocities, accelerations: Trajectory data arrays
        segments: List of (start_time, end_time, color, label) tuples
        title: Plot title
        save_path: Directory to save plot
        filename: Output filename
    """
    fig = plt.figure(figsize=(18, 13))
    line_width = 2.5
    grid_alpha = 0.2
    phase_line_alpha = 0.25

    # segment backgrounds
    def add_segment_backgrounds(ax):
        for start, end, color, *_ in segments:
            ax.axvspan(start, end, alpha=0.05, color=color, label='_nolegend_')
        for start, *_ in segments[1:]:  # Vertical lines at segment boundaries
            ax.axvline(x=start, color='gray', linestyle='--',
                      alpha=phase_line_alpha, linewidth=1.5)

    # y-axis limits
    def calc_ylim(data):
        data_min = min(data[:, i].min() for i in range(3))
        data_max = max(data[:, i].max() for i in range(3))
        margin = (data_max - data_min) * 0.1
        return [data_min - margin, data_max + margin]

    ylims = [calc_ylim(positions), calc_ylim(velocities), calc_ylim(accelerations)]
    data_arrays = [positions, velocities, accelerations]
    ylabels = ['Position (m)', 'Velocity (m/s)', 'Acceleration (m/s²)']

    # 3x3 grid
    for row_idx, (data, ylabel, ylim) in enumerate(zip(data_arrays, ylabels, ylims)):
        for col_idx, (color, axis_name) in enumerate([('r', 'X'), ('g', 'Y'), ('b', 'Z')]):
            ax = plt.subplot(3, 3, row_idx * 3 + col_idx + 1)
            add_segment_backgrounds(ax)
            ax.plot(t, data[:, col_idx], f'{color}-', linewidth=line_width)
            ax.set_xlabel('Time (s)', fontsize=11)
            ax.set_ylabel(ylabel, fontsize=11)
            ax.set_title(f'{axis_name} {ylabel.split()[0]}', fontsize=12, fontweight='bold')
            ax.grid(True, alpha=grid_alpha, linestyle=':')
            ax.set_xlim([t[0], t[-1]])
            ax.set_ylim(ylim)
            if row_idx > 0:
                ax.axhline(y=0, color='k', linestyle='-', alpha=0.2, linewidth=0.8)

    # legend
    from matplotlib.patches import Patch
    legend_elements = [Patch(facecolor=color, alpha=0.2, label=label)
                      for _, _, color, label, *_ in segments]
    plt.subplot(3, 3, 3).legend(handles=legend_elements, loc='upper right',
                                fontsize=9, framealpha=0.95)

    plt.suptitle(title, fontsize=15, fontweight='bold', y=0.998)
    plt.tight_layout(rect=[0, 0, 1, 0.995])

    if not os.path.exists(save_path):
        os.makedirs(save_path)
    plt.savefig(os.path.join(save_path, filename), dpi=300, bbox_inches='tight')
    plt.close(fig)


def plot_trajectory_3d(t, positions, segments, title, save_path, filename,
                       arrow_interval_sec=1.0, arrow_scale=0.15):
    """
    Plot 3D trajectory with directional arrows.

    Parameters:
        t: Time array
        positions: Position data array
        segments: List of (start_time, end_time, color, label, arrow_color) tuples
        title: Plot title
        save_path: Directory to save plot
        filename: Output filename
        arrow_interval_sec: Time interval between arrows (seconds)
        arrow_scale: Arrow length scale
    """
    fig = plt.figure(figsize=(14, 10))
    ax_3d = fig.add_subplot(111, projection='3d')

    dt = t[1] - t[0]

    # plot segments
    for start_t, end_t, color, label, *_ in segments:
        start_idx = int(start_t / dt)
        end_idx = int(end_t / dt) if end_t < t[-1] else len(t)
        ax_3d.plot(positions[start_idx:end_idx, 0],
                  positions[start_idx:end_idx, 1],
                  positions[start_idx:end_idx, 2],
                  '-', color=color, linewidth=3, alpha=0.7, label=label)

    # directional arrows
    arrow_interval = int(arrow_interval_sec / dt)
    for i in range(0, len(t), arrow_interval):
        if i + arrow_interval < len(t):
            direction = positions[i + arrow_interval // 2] - positions[i]
            direction_norm = np.linalg.norm(direction)
            if direction_norm > 0:
                direction = direction / direction_norm * arrow_scale

                arrow_color = 'navy'
                for start_t, end_t, _, _, *extra in segments:
                    if len(extra) > 0 and start_t <= t[i] < end_t:
                        arrow_color = extra[0]
                        break

                ax_3d.quiver(positions[i, 0], positions[i, 1], positions[i, 2],
                           direction[0], direction[1], direction[2],
                           color=arrow_color, alpha=0.85, arrow_length_ratio=0.25,
                           linewidth=3.5)

    # markers
    ax_3d.scatter(positions[0, 0], positions[0, 1], positions[0, 2],
                 c='lime', s=300, marker='o', edgecolors='black', linewidths=2,
                 zorder=10, label='Start (t=0s)')
    ax_3d.scatter(positions[-1, 0], positions[-1, 1], positions[-1, 2],
                 c='red', s=300, marker='X', edgecolors='black', linewidths=2,
                 zorder=10, label=f'End (t={t[-1]:.0f}s)')

    # labels
    ax_3d.text(positions[0, 0] - 0.2, positions[0, 1] - 0.2, positions[0, 2],
              'START', fontsize=11, fontweight='bold', color='darkgreen')
    ax_3d.text(positions[-1, 0] + 0.2, positions[-1, 1] + 0.2, positions[-1, 2],
              'END', fontsize=11, fontweight='bold', color='darkred')

    # formatting
    ax_3d.set_xlabel('X Position (m)', fontsize=12, fontweight='bold', labelpad=10)
    ax_3d.set_ylabel('Y Position (m)', fontsize=12, fontweight='bold', labelpad=10)
    ax_3d.set_zlabel('Z Position (m)', fontsize=12, fontweight='bold', labelpad=10)
    ax_3d.set_title(title, fontsize=14, fontweight='bold', pad=20)
    ax_3d.legend(loc='upper left', fontsize=11, framealpha=0.9)
    ax_3d.grid(True, alpha=0.3)

    max_range = np.array([positions[:, i].max() - positions[:, i].min()
                         for i in range(3)]).max() / 2.0
    mid = [(positions[:, i].max() + positions[:, i].min()) * 0.5 for i in range(3)]

    ax_3d.set_xlim(mid[0] - max_range, mid[0] + max_range)
    ax_3d.set_ylim(mid[1] - max_range, mid[1] + max_range)
    ax_3d.set_zlim(mid[2] - max_range, mid[2] + max_range)

    ax_3d.view_init(elev=20, azim=45)

    for axis in [ax_3d.xaxis, ax_3d.yaxis, ax_3d.zaxis]:
        axis.pane.fill = False
        axis.pane.set_edgecolor('gray')
        axis.pane.set_alpha(0.1)

    plt.tight_layout()
    plt.savefig(os.path.join(save_path, filename), dpi=300, bbox_inches='tight')
    plt.close(fig)


def plot_circle_trajectory(save_path='trajectory/results'):
    """Plot circular trajectory using generic plotting functions."""
    print("Generating circular trajectory plots...")

    t, positions, velocities, accelerations = compute_trajectory_data(
        circle.circle, tf=15, dt=0.01
    )

    segments = [
        (0, 5, 'blue', 'Phase 1: Transition (0-5s)', 'navy'),
        (5, 10, 'red', 'Phase 2: Circle (5-10s)', 'maroon'),
        (10, 15, 'green', 'Phase 3: Return (10-15s)', 'darkgreen')
    ]

    plot_trajectory_components(
        t, positions, velocities, accelerations,
        segments,
        'Circular Trajectory - Position, Velocity, and Acceleration Components',
        save_path,
        'circle_trajectory_components.png'
    )

    plot_trajectory_3d(
        t, positions, segments,
        '3D Circular Trajectory\n(Arrows show direction of motion)',
        save_path,
        'circle_trajectory_3d.png',
        arrow_interval_sec=2.0,
        arrow_scale=0.35
    )

    print(f"\nCircular trajectory plots generated successfully!")
    print(f"Total duration: {t[-1]:.2f} seconds")
    print(f"Number of samples: {len(t)}")


def plot_diamond_trajectory(save_path='trajectory/results'):
    """Plot diamond trajectory using generic plotting functions."""
    print("Generating diamond trajectory plots...")

    t, positions, velocities, accelerations = compute_trajectory_data(
        diamond.diamond, tf=8, dt=0.01
    )

    segments = [
        (0, 2, 'blue', 'Seg 1 (0-2s)', 'navy'),
        (2, 4, 'red', 'Seg 2 (2-4s)', 'maroon'),
        (4, 6, 'green', 'Seg 3 (4-6s)', 'darkgreen'),
        (6, 8, 'purple', 'Seg 4 (6-8s)', 'purple')
    ]

    plot_trajectory_components(
        t, positions, velocities, accelerations,
        segments,
        'Diamond Trajectory - Position, Velocity, and Acceleration Components',
        save_path,
        'diamond_trajectory_components.png'
    )

    plot_trajectory_3d(
        t, positions, segments,
        '3D Diamond Trajectory\n(Arrows show direction of motion)',
        save_path,
        'diamond_trajectory_3d.png',
        arrow_interval_sec=1.0,
        arrow_scale=0.15
    )

    print(f"\nDiamond trajectory plots generated successfully!")
    print(f"Total duration: {t[-1]:.2f} seconds")
    print(f"Number of samples: {len(t)}")


def plot_tracking_results(logger_data_file, trajectory_type, duration, save_path='results/duration_test'):
    """
    Plot tracking results: 3D trajectory, position tracking with error, and compute RMSE.

    Parameters:
        logger_data_file: Path to .npy file with logger data
        trajectory_type: 'circle' or 'diamond'
        duration: Duration of trajectory in seconds
        save_path: Directory to save plots
    """
    import numpy as np
    from mpl_toolkits.mplot3d import Axes3D

    if trajectory_type == 'circle':
        trajectory_func = circle.circle
    elif trajectory_type == 'diamond':
        trajectory_func = diamond.diamond
    else:
        raise ValueError(f"Unknown trajectory type: {trajectory_type}")

    data = np.load(logger_data_file)
    timestamps = data['timestamps'][0]
    states = data['states'][0]
    des_states = data['des_states'][0]

    valid_idx = timestamps > 0
    timestamps = timestamps[valid_idx]
    states = states[:, valid_idx]
    des_states = des_states[:, valid_idx]

    actual_pos = states[0:3, :].T
    des_pos = des_states[0:3, :].T

    pos_error = actual_pos - des_pos
    rmse_x = np.sqrt(np.mean(pos_error[:, 0]**2))
    rmse_y = np.sqrt(np.mean(pos_error[:, 1]**2))
    rmse_z = np.sqrt(np.mean(pos_error[:, 2]**2))
    rmse_total = np.sqrt(np.mean(np.sum(pos_error**2, axis=1)))

    print(f"\n{trajectory_type.upper()} Trajectory (tf={duration}s) RMSE:")
    print(f"  RMSE X: {rmse_x:.4f} m")
    print(f"  RMSE Y: {rmse_y:.4f} m")
    print(f"  RMSE Z: {rmse_z:.4f} m")
    print(f"  RMSE Total: {rmse_total:.4f} m")

    if not os.path.exists(save_path):
        os.makedirs(save_path)

    fig_3d = plt.figure(figsize=(10, 8))
    ax1 = fig_3d.add_subplot(111, projection='3d')
    ax1.plot(actual_pos[:, 0], actual_pos[:, 1], actual_pos[:, 2], 'b-', linewidth=2, label='Actual', alpha=0.7)
    ax1.plot(des_pos[:, 0], des_pos[:, 1], des_pos[:, 2], 'r--', linewidth=2, label='Desired', alpha=0.7)
    ax1.scatter(actual_pos[0, 0], actual_pos[0, 1], actual_pos[0, 2], c='lime', s=100, marker='o', label='Start')
    ax1.scatter(actual_pos[-1, 0], actual_pos[-1, 1], actual_pos[-1, 2], c='darkred', s=100, marker='X', label='End')
    ax1.set_xlabel('X [m]', fontweight='bold')
    ax1.set_ylabel('Y [m]', fontweight='bold')
    ax1.set_zlabel('Z [m]', fontweight='bold')
    ax1.set_title(f'{trajectory_type.capitalize()} 3D Trajectory (Duration={duration}s)', fontweight='bold', fontsize=14)
    ax1.legend()
    ax1.grid(True, alpha=0.3)
    plt.tight_layout()
    filename_3d = f'{trajectory_type}_tf{duration}s_3d.png'
    plt.savefig(os.path.join(save_path, filename_3d), dpi=300, bbox_inches='tight')
    plt.close(fig_3d)
    print(f"Saved: {os.path.join(save_path, filename_3d)}")

    fig = plt.figure(figsize=(12, 10))
    colors = ['r', 'g', 'b']
    labels = ['X', 'Y', 'Z']

    # Left column: Position tracking (desired vs actual)
    for i, (col, lbl) in enumerate(zip(colors, labels)):
        ax = fig.add_subplot(3, 2, i*2 + 1)
        ax.plot(timestamps, des_pos[:, i], f'{col}--', linewidth=2, label=f'Des {lbl}', alpha=0.7)
        ax.plot(timestamps, actual_pos[:, i], f'{col}-', linewidth=1.5, label=f'Act {lbl}')
        ax.set_xlabel('Time [s]', fontweight='bold')
        ax.set_ylabel(f'{lbl} Position [m]', fontweight='bold')
        ax.set_title(f'{lbl} Position Tracking', fontweight='bold')
        ax.legend()
        ax.grid(True, alpha=0.3)

    # Right column: Tracking error
    for i, (col, lbl) in enumerate(zip(colors, labels)):
        ax = fig.add_subplot(3, 2, i*2 + 2)
        ax.plot(timestamps, pos_error[:, i], f'{col}-', linewidth=1.5)
        ax.axhline(y=0, color='k', linestyle='--', alpha=0.5)
        ax.set_xlabel('Time [s]', fontweight='bold')
        ax.set_ylabel(f'{lbl} Error [m]', fontweight='bold')
        ax.set_title(f'{lbl} Tracking Error (RMSE={[rmse_x, rmse_y, rmse_z][i]:.4f}m)', fontweight='bold')
        ax.grid(True, alpha=0.3)

    plt.suptitle(f'{trajectory_type.capitalize()} Trajectory Tracking (Duration={duration}s, RMSE={rmse_total:.4f}m)',
                 fontsize=16, fontweight='bold')
    plt.tight_layout()

    filename = f'{trajectory_type}_tf{duration}s_tracking.png'
    plt.savefig(os.path.join(save_path, filename), dpi=300, bbox_inches='tight')
    plt.close(fig)
    print(f"Saved: {os.path.join(save_path, filename)}")

    return rmse_total, rmse_x, rmse_y, rmse_z


def plot_all_duration_tests(results_dir='results/duration_test'):
    """
    Automatically process all .npy files in results directory and generate plots.
    Expected order: circle 10s, 15s, 20s, then diamond 6s, 8s, 12s
    """
    import glob

    npy_files = sorted(glob.glob(os.path.join(results_dir, '*.npy')))

    if not npy_files:
        print(f"No .npy files found in {results_dir}")
        return

    print(f"Found {len(npy_files)} .npy files")

    expected = [
        ('diamond', 6),
        ('diamond', 8),
        ('diamond', 12),
        ('circle', 10),
        ('circle', 15),
        ('circle', 20),
    ]

    results = []
    for i, npy_file in enumerate(npy_files):
        if i < len(expected):
            traj_type, duration = expected[i]
            print(f"\nProcessing: {os.path.basename(npy_file)}")
            print(f"  Trajectory: {traj_type}, Duration: {duration}s")

            try:
                rmse_total, rmse_x, rmse_y, rmse_z = plot_tracking_results(
                    npy_file, traj_type, duration, results_dir
                )
                results.append((traj_type, duration, rmse_total, rmse_x, rmse_y, rmse_z))
            except Exception as e:
                print(f"  ERROR: {e}")
                import traceback
                traceback.print_exc()
        else:
            print(f"\nSkipping extra file: {os.path.basename(npy_file)}")

    print("\n" + "="*70)
    print("SUMMARY OF RMSE RESULTS")
    print("="*70)
    print(f"{'Trajectory':<12} {'Duration':<10} {'RMSE Total':<12} {'RMSE X':<10} {'RMSE Y':<10} {'RMSE Z':<10}")
    print("-"*70)
    for traj, dur, rt, rx, ry, rz in results:
        print(f"{traj:<12} {dur:<10} {rt:<12.4f} {rx:<10.4f} {ry:<10.4f} {rz:<10.4f}")
    print("="*70)

    return results

def plot_gain_overlays(results_dir='results/gains', output_dir='results'):
    import glob

    def parse_kp_kd(name):
        """
        name: folder name like 'circle_kp1.0_kd0.4'
        returns (kp_val, kd_val) as floats (None if missing)
        """
        kp_val = kd_val = None
        for part in name.split('_'):
            if part.startswith('kp'):
                try:
                    kp_val = float(part[2:])
                except ValueError:
                    pass
            elif part.startswith('kd'):
                try:
                    kd_val = float(part[2:])
                except ValueError:
                    pass
        return kp_val, kd_val

    for traj in ['circle', 'diamond']:
        dur = 15 if traj == 'circle' else 8

        for gain_type in ['kp', 'kd']:

            # Grab *all* folders for this trajectory; we'll filter later
            pattern = f"{traj}_kp*"
            folders = sorted(glob.glob(os.path.join(results_dir, pattern)))
            if not folders:
                continue

            # Load all runs and compute errors
            runs = []
            for folder in folders:
                name = os.path.basename(folder)
                kp_val, kd_val = parse_kp_kd(name)
                if kp_val is None:  # malformed name
                    continue

                npy_files = glob.glob(os.path.join(folder, '*.npy'))
                if not npy_files:
                    continue

                data = np.load(npy_files[0])
                timestamps = data['timestamps'][0]
                states = data['states'][0]
                des_states = data['des_states'][0]

                valid_idx = timestamps > 0
                timestamps = timestamps[valid_idx]
                states = states[:, valid_idx]
                des_states = des_states[:, valid_idx]

                actual_pos = states[0:3, :].T
                des_pos = des_states[0:3, :].T
                pos_error = actual_pos - des_pos

                rmse_x = np.sqrt(np.mean(pos_error[:, 0] ** 2))
                rmse_y = np.sqrt(np.mean(pos_error[:, 1] ** 2))
                rmse_z = np.sqrt(np.mean(pos_error[:, 2] ** 2))
                rmse_total = np.sqrt(np.mean(np.sum(pos_error ** 2, axis=1)))

                runs.append(
                    dict(
                        kp=kp_val,
                        kd=kd_val,
                        timestamps=timestamps,
                        actual_pos=actual_pos,
                        des_pos=des_pos,
                        pos_error=pos_error,
                        rmse_x=rmse_x,
                        rmse_y=rmse_y,
                        rmse_z=rmse_z,
                        rmse_total=rmse_total,
                    )
                )

            if not runs:
                continue

            # --- Select only the sweep we care about ---
            if gain_type == 'kp':
                # Find kd that has the most distinct kp values => kp sweep
                kd_to_kps = {}
                for r in runs:
                    if r['kd'] is None:
                        continue
                    kd_to_kps.setdefault(r['kd'], set()).add(r['kp'])
                kd_ref = max(kd_to_kps.items(), key=lambda kv: len(kv[1]))[0]
                selected = [r for r in runs if r['kd'] == kd_ref]
                selected_label_extra = f", kd={kd_ref:.2f}"
            else:  # gain_type == 'kd'
                # Find kp that has the most distinct kd values => kd sweep
                kp_to_kds = {}
                for r in runs:
                    if r['kd'] is None:
                        continue
                    kp_to_kds.setdefault(r['kp'], set()).add(r['kd'])
                kp_ref = max(kp_to_kds.items(), key=lambda kv: len(kv[1]))[0]
                selected = [r for r in runs if r['kp'] == kp_ref]
                selected_label_extra = f", kp={kp_ref:.2f}"

            # Sort by the gain we’re actually comparing
            if gain_type == 'kp':
                selected.sort(key=lambda r: r['kp'], reverse=True)
            else:
                selected.sort(key=lambda r: r['kd'], reverse=True)

            n = len(selected)
            if n == 0:
                continue

            fig = plt.figure(figsize=(12, 10))
            cmap = plt.get_cmap('tab10', n)

            # Create axes in 3x2 layout (left column: position, right column: error)
            axes = []
            for i in range(3):
                axes.append([
                    fig.add_subplot(3, 2, i*2 + 1),  # Position
                    fig.add_subplot(3, 2, i*2 + 2)   # Error
                ])

            for idx, r in enumerate(selected):
                color = cmap(idx)
                gain_val = r['kp'] if gain_type == 'kp' else r['kd']
                label = (
                    f"{gain_type.upper()}={gain_val:.2f} "
                    f"(RMSE={r['rmse_total']:.4f}m{selected_label_extra})"
                )

                ts = r['timestamps']
                ap = r['actual_pos']
                dp = r['des_pos']
                pe = r['pos_error']

                for i, lbl in enumerate(['X', 'Y', 'Z']):
                    axes[i][0].plot(ts, ap[:, i], color=color, linewidth=1.5,
                                    label=label, alpha=0.8)
                    axes[i][1].plot(ts, pe[:, i], color=color, linewidth=1.5,
                                    label=label, alpha=0.8)

            # Overplot desired once (from first run)
            first = selected[0]
            ts = first['timestamps']
            dp = first['des_pos']

            for i, lbl in enumerate(['X', 'Y', 'Z']):
                axes[i][0].plot(ts, dp[:, i], 'k--', linewidth=2,
                                label='Desired', alpha=0.6)
                axes[i][0].set_xlabel('Time [s]', fontweight='bold')
                axes[i][0].set_ylabel(f'{lbl} Position [m]', fontweight='bold')
                axes[i][0].set_title(f'{lbl} Position Tracking', fontweight='bold')
                axes[i][0].legend()
                axes[i][0].grid(True, alpha=0.3)

                axes[i][1].axhline(y=0, color='k', linestyle='--', alpha=0.5)
                axes[i][1].set_xlabel('Time [s]', fontweight='bold')
                axes[i][1].set_ylabel(f'{lbl} Error [m]', fontweight='bold')
                axes[i][1].set_title(f'{lbl} Tracking Error', fontweight='bold')
                axes[i][1].legend()
                axes[i][1].grid(True, alpha=0.3)

            plt.suptitle(
                f"{traj.capitalize()} Trajectory - {gain_type.upper()} Gain Comparison (tf={dur}s)",
                fontsize=16, fontweight='bold'
            )
            plt.tight_layout()

            filename = f'overlay_{gain_type}_{traj}.png'
            if not os.path.exists(output_dir):
                os.makedirs(output_dir)
            plt.savefig(os.path.join(output_dir, filename), dpi=300, bbox_inches='tight')
            plt.close(fig)
            print(f"Saved: {os.path.join(output_dir, filename)}")

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description='Plot trajectory results for RBE 502 Phase 2')
    parser.add_argument('--trajectory',
                       type=str,
                       default='circle',
                       choices=['circle', 'diamond', 'both'],
                       help='Which trajectory to plot (default: circle)')
    parser.add_argument('--save_path',
                       type=str,
                       default='trajectory/results',
                       help='Path to save plots (default: trajectory/results)')
    parser.add_argument('--tracking',
                       type=str,
                       default=None,
                       help='Logger data file (.npy) for tracking analysis')
    parser.add_argument('--duration',
                       type=int,
                       default=10,
                       help='Trajectory duration in seconds')
    parser.add_argument('--all_duration_tests',
                       action='store_true',
                       help='Process all duration test .npy files in results/duration_test')
    parser.add_argument('--gain_overlays',
                       action='store_true',
                       help='Generate gain comparison overlay plots')

    args = parser.parse_args()

    if args.gain_overlays:
        plot_gain_overlays()
    elif args.all_duration_tests:
        plot_all_duration_tests(args.save_path)
    elif args.tracking:
        plot_tracking_results(args.tracking, args.trajectory, args.duration, args.save_path)
    else:
        if args.trajectory in ['circle', 'both']:
            plot_circle_trajectory(args.save_path)

        if args.trajectory in ['diamond', 'both']:
            plot_diamond_trajectory(args.save_path)

import numpy as np
import matplotlib.pyplot as plt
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

    args = parser.parse_args()

    if args.trajectory in ['circle', 'both']:
        plot_circle_trajectory(args.save_path)

    if args.trajectory in ['diamond', 'both']:
        plot_diamond_trajectory(args.save_path)

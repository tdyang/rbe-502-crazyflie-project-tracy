"""Script demonstrating circular trajectory tracking with PID control.

The simulation runs a drone following the circular trajectory from circle.py
using PID control from DSLPIDControl.

Example
-------
In a terminal, run as:

    $ python circle_trajectory_tracking.py

Notes
-----
The drone follows a 3-phase circular trajectory:
- Phase 1 (0-5s): Transition from hover to circle start
- Phase 2 (5-10s): Circular motion
- Phase 3 (10-15s): Return to hover

"""
import os
import sys
import time
import argparse
from datetime import datetime
import numpy as np
import matplotlib.pyplot as plt

# Add trajectory module to path
trajectory_path = os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', 'trajectory')
sys.path.insert(0, trajectory_path)

from gym_pybullet_drones.utils.enums import DroneModel, Physics
from gym_pybullet_drones.envs.CtrlAviary import CtrlAviary
from gym_pybullet_drones.control.DSLPIDControl import DSLPIDControl
from gym_pybullet_drones.utils.Logger import Logger
from gym_pybullet_drones.utils.utils import sync, str2bool

# Import the circle trajectory module
import circle

DEFAULT_DRONES = DroneModel("cf2x")
DEFAULT_NUM_DRONES = 1
DEFAULT_PHYSICS = Physics("pyb")
DEFAULT_GUI = True
DEFAULT_RECORD_VISION = False
DEFAULT_PLOT = True
DEFAULT_USER_DEBUG_GUI = False
DEFAULT_OBSTACLES = False
DEFAULT_SIMULATION_FREQ_HZ = 240
DEFAULT_CONTROL_FREQ_HZ = 48
DEFAULT_DURATION_SEC = 16  # 15s trajectory + 1s buffer
DEFAULT_OUTPUT_FOLDER = 'results'
DEFAULT_COLAB = False

def run(
        drone=DEFAULT_DRONES,
        num_drones=DEFAULT_NUM_DRONES,
        physics=DEFAULT_PHYSICS,
        gui=DEFAULT_GUI,
        record_video=DEFAULT_RECORD_VISION,
        plot=DEFAULT_PLOT,
        user_debug_gui=DEFAULT_USER_DEBUG_GUI,
        obstacles=DEFAULT_OBSTACLES,
        simulation_freq_hz=DEFAULT_SIMULATION_FREQ_HZ,
        control_freq_hz=DEFAULT_CONTROL_FREQ_HZ,
        duration_sec=DEFAULT_DURATION_SEC,
        output_folder=DEFAULT_OUTPUT_FOLDER,
        colab=DEFAULT_COLAB
        ):

    #### Initialize the simulation #############################
    # Start at the initial hover position [0, 0, 0.5]
    INIT_XYZS = np.array([[0, 0, 0.5] for i in range(num_drones)])
    INIT_RPYS = np.array([[0, 0, 0] for i in range(num_drones)])

    #### Create the environment ################################
    env = CtrlAviary(drone_model=drone,
                        num_drones=num_drones,
                        initial_xyzs=INIT_XYZS,
                        initial_rpys=INIT_RPYS,
                        physics=physics,
                        neighbourhood_radius=10,
                        pyb_freq=simulation_freq_hz,
                        ctrl_freq=control_freq_hz,
                        gui=gui,
                        record=record_video,
                        obstacles=obstacles,
                        user_debug_gui=user_debug_gui
                        )

    #### Obtain the PyBullet Client ID from the environment ####
    PYB_CLIENT = env.getPyBulletClient()

    #### Initialize the logger #################################
    logger = Logger(logging_freq_hz=control_freq_hz,
                    num_drones=num_drones,
                    output_folder=output_folder,
                    colab=colab
                    )

    #### Initialize the controllers ############################
    if drone in [DroneModel.CF2X, DroneModel.CF2P]:
        ctrl = [DSLPIDControl(drone_model=drone) for i in range(num_drones)]

    #### Run the simulation ####################################
    action = np.zeros((num_drones, 4))
    START = time.time()

    # Storage for trajectory data
    trajectory_data = {
        'time': [],
        'desired_pos': [],
        'desired_vel': [],
        'desired_acc': [],
        'actual_pos': [],
        'tracking_error': []
    }

    for i in range(0, int(duration_sec * env.CTRL_FREQ)):

        #### Get current time ##################################
        current_time = i / env.CTRL_FREQ

        #### Get desired state from trajectory #################
        # Reference: Project Statement Page 3, Section 1.3
        desired_state = circle.circle(current_time, tf=15)

        pos = desired_state["pos"]
        vel = desired_state["vel"]
        acc = desired_state["acc"]

        #### Step the simulation ###################################
        obs, reward, terminated, truncated, info = env.step(action)

        #### Compute control for each drone ####################
        for j in range(num_drones):
            action[j, :], _, des_rpy = ctrl[j].computeControlFromState(
                                                control_timestep=env.CTRL_TIMESTEP,
                                                state=obs[j],
                                                target_pos=pos,
                                                target_vel=vel,
                                                target_rpy=INIT_RPYS[j, :],
                                                target_acc=acc
                                                )

        #### Log the simulation ####################################
        for j in range(num_drones):
            logger.log(drone=j,
                       timestamp=current_time,
                       state=obs[j],
                       des_state=np.hstack([pos, vel, des_rpy, np.array([0, 0, 0])]),
                       control=np.hstack([pos, INIT_RPYS[j, :], np.zeros(6)])
                       )

        #### Store trajectory data #################################
        current_pos = obs[0][0:3]
        tracking_error = np.linalg.norm(current_pos - pos)

        trajectory_data['time'].append(current_time)
        trajectory_data['desired_pos'].append(pos.copy())
        trajectory_data['desired_vel'].append(vel.copy())
        trajectory_data['desired_acc'].append(acc.copy())
        trajectory_data['actual_pos'].append(current_pos.copy())
        trajectory_data['tracking_error'].append(tracking_error)

        #### Printout ##############################################
        if i % (env.CTRL_FREQ // 2) == 0:  # Print twice per second
            print(f"t={current_time:5.2f}s | Desired: {pos} | Actual: {current_pos} | Error: {tracking_error:.4f}m")

        env.render()

        #### Sync the simulation ###################################
        if gui:
            sync(i, START, env.CTRL_TIMESTEP)

    #### Close the environment #################################
    env.close()

    #### Calculate final metrics ################################
    max_error = np.max(trajectory_data['tracking_error'])
    mean_error = np.mean(trajectory_data['tracking_error'])
    final_error = trajectory_data['tracking_error'][-1]

    #### Print results ##########################################
    print(f"\n{'='*70}")
    print(f"TRAJECTORY TRACKING RESULTS:")
    print(f"{'='*70}")
    print(f"Maximum Tracking Error:  {max_error:.6f} m")
    print(f"Mean Tracking Error:     {mean_error:.6f} m")
    print(f"Final Tracking Error:    {final_error:.6f} m")
    print(f"{'='*70}\n")

    #### Save trajectory data ##################################
    np.savez(os.path.join(output_folder, 'circle_trajectory_data.npz'),
             time=np.array(trajectory_data['time']),
             desired_pos=np.array(trajectory_data['desired_pos']),
             desired_vel=np.array(trajectory_data['desired_vel']),
             desired_acc=np.array(trajectory_data['desired_acc']),
             actual_pos=np.array(trajectory_data['actual_pos']),
             tracking_error=np.array(trajectory_data['tracking_error']))

    print(f"Trajectory data saved to {output_folder}/circle_trajectory_data.npz")

    #### Plot the simulation results ###########################
    if plot:
        logger.plot()

        # Additional plot: tracking error over time
        plt.figure(figsize=(10, 4))
        plt.plot(trajectory_data['time'], trajectory_data['tracking_error'])
        plt.xlabel('Time (s)')
        plt.ylabel('Tracking Error (m)')
        plt.title('Trajectory Tracking Error')
        plt.grid(True)
        plt.tight_layout()
        plt.savefig(os.path.join(output_folder, 'tracking_error.png'))
        plt.show()


if __name__ == "__main__":
    #### Define and parse (optional) arguments for the script ##
    parser = argparse.ArgumentParser(description='Circular trajectory tracking using CtrlAviary and DSLPIDControl')
    parser.add_argument('--drone',              default=DEFAULT_DRONES,     type=DroneModel,    help='Drone model (default: CF2X)', metavar='', choices=DroneModel)
    parser.add_argument('--num_drones',         default=DEFAULT_NUM_DRONES,          type=int,           help='Number of drones (default: 1)', metavar='')
    parser.add_argument('--physics',            default=DEFAULT_PHYSICS,      type=Physics,       help='Physics updates (default: PYB)', metavar='', choices=Physics)
    parser.add_argument('--gui',                default=DEFAULT_GUI,       type=str2bool,      help='Whether to use PyBullet GUI (default: True)', metavar='')
    parser.add_argument('--record_video',       default=DEFAULT_RECORD_VISION,      type=str2bool,      help='Whether to record a video (default: False)', metavar='')
    parser.add_argument('--plot',               default=DEFAULT_PLOT,       type=str2bool,      help='Whether to plot the simulation results (default: True)', metavar='')
    parser.add_argument('--user_debug_gui',     default=DEFAULT_USER_DEBUG_GUI,      type=str2bool,      help='Whether to add debug lines and parameters to the GUI (default: False)', metavar='')
    parser.add_argument('--obstacles',          default=DEFAULT_OBSTACLES,       type=str2bool,      help='Whether to add obstacles to the environment (default: False)', metavar='')
    parser.add_argument('--simulation_freq_hz', default=DEFAULT_SIMULATION_FREQ_HZ,        type=int,           help='Simulation frequency in Hz (default: 240)', metavar='')
    parser.add_argument('--control_freq_hz',    default=DEFAULT_CONTROL_FREQ_HZ,         type=int,           help='Control frequency in Hz (default: 48)', metavar='')
    parser.add_argument('--duration_sec',       default=DEFAULT_DURATION_SEC,         type=int,           help='Duration of the simulation in seconds (default: 16)', metavar='')
    parser.add_argument('--output_folder',     default=DEFAULT_OUTPUT_FOLDER, type=str,           help='Folder where to save logs (default: "results")', metavar='')
    parser.add_argument('--colab',              default=DEFAULT_COLAB, type=bool,           help='Whether example is being run by a notebook (default: "False")', metavar='')
    ARGS = parser.parse_args()

    run(**vars(ARGS))

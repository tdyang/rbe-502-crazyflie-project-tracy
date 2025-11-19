"""Script demonstrating the joint use of simulation and control.

The simulation is run by a `CtrlAviary` environment.
The control is given by the PID implementation in `DSLPIDControl`.

Example
-------
In a terminal, run as:

    $ python pid_1_drone.py

Notes
-----
The drones move to a desired state and hovers there.

"""
import os
import time
import argparse
from datetime import datetime
import pdb
import math
import random
import numpy as np
import pybullet as p
import matplotlib.pyplot as plt

from gym_pybullet_drones.utils.enums import DroneModel, Physics
from gym_pybullet_drones.envs.CtrlAviary import CtrlAviary
from gym_pybullet_drones.control.DSLPIDControl import DSLPIDControl
from gym_pybullet_drones.utils.Logger import Logger
from gym_pybullet_drones.utils.utils import sync, str2bool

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
DEFAULT_DURATION_SEC = 7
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
    H = .1
    H_STEP = .05
    R = .3
    INIT_XYZS = np.array([[R*np.cos((i/6)*2*np.pi+np.pi/2), R*np.sin((i/6)*2*np.pi+np.pi/2)-R, H+i*H_STEP] for i in range(num_drones)])
    INIT_RPYS = np.array([[0, 0,  i * (np.pi/2)/num_drones] for i in range(num_drones)])

    #### Set destination state ######################
    destination_state = {
            'pos': np.array([random.uniform(-2, 2), random.uniform(-2, 2), random.uniform(0.5, 2)]),
            'vel': np.array([0.0, 0.0, 0.0]),
            'acc': np.array([0.0, 0.0, 0.0]),
            'jerk': np.array([0, 0, 0]),
            'yaw': 0,
            'yawdot': 0
        }

    # Track error and settling time
    settled = False
    settling_time = None
    error_threshold = 0.05  # meters
    settling_window = 0.1  # seconds - must stay below threshold for this duration
    first_settled_time = None
    position_errors = []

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
    action = np.zeros((num_drones,4))
    START = time.time()
    elapsed = 0
    des_st = destination_state
    for i in range(0, int(duration_sec*env.CTRL_FREQ)):

        #### Step the simulation ###################################
        obs, reward, terminated, truncated, info = env.step(action)

        pos = des_st["pos"]
        vel = des_st["vel"]
        acc = des_st["acc"]

        #### Compute control #############
        for j in range(num_drones):
            action[j, :], _, des_rpy = ctrl[j].computeControlFromState(control_timestep=env.CTRL_TIMESTEP,
                                                                    state=obs[j],                                                                
                                                                    target_pos=pos,
                                                                    target_vel=vel,
                                                                    target_rpy=INIT_RPYS[j, :],
                                                                    target_acc=acc
                                                                    )

        #### Log the simulation ####################################
        for j in range(num_drones):
            logger.log(drone=j,
                       timestamp=i/env.CTRL_FREQ,
                       state=obs[j],
                       des_state=np.hstack([pos, vel, des_rpy, np.array([0, 0, 0])]),
                       control=np.hstack([pos, INIT_RPYS[j, :], np.zeros(6)])
                       )

        #### Track position error and settling time ################
        current_pos = obs[0][0:3]
        position_error = np.linalg.norm(current_pos - pos)
        position_errors.append(position_error)
        current_time = i / env.CTRL_FREQ

        # Check if error is below threshold
        if position_error < error_threshold:
            if first_settled_time is None:
                first_settled_time = current_time
            # Check if settled for long enough
            if current_time - first_settled_time >= settling_window:
                if settling_time is None:
                    settling_time = first_settled_time
                    settled = True
        else:
            # Reset if error goes above threshold
            first_settled_time = None

        #### Printout ##############################################
        env.render()

        #### Sync the simulation ###################################
        if gui:
            sync(i, START, env.CTRL_TIMESTEP)
        
        elapsed = elapsed + 1/env.CTRL_FREQ

    #### Close the environment #################################
    env.close()

    #### Calculate final metrics ################################
    final_pos = obs[0][0:3]
    final_error = np.linalg.norm(final_pos - destination_state['pos'])
    error_passed = final_error < error_threshold
    settling_passed = settling_time is not None and settling_time < 5.0

    #### Print results ##########################################
    print(f"\n{'='*70}")
    print(f"RESULTS:")
    print(f"{'='*70}")
    print(f"Destination:     x={destination_state['pos'][0]:7.4f}, y={destination_state['pos'][1]:7.4f}, z={destination_state['pos'][2]:7.4f}")
    print(f"Final Position:  x={final_pos[0]:7.4f}, y={final_pos[1]:7.4f}, z={final_pos[2]:7.4f}")
    print(f"Final Error:     {final_error:.6f} m")
    print(f"Error Status:    {'PASS' if error_passed else 'FAIL'} (threshold: {error_threshold} m)")
    print(f"Settling Time:   {settling_time if settling_time else 'N/A'} s")
    print(f"Settling Status: {'PASS' if settling_passed else 'FAIL'} (threshold: 5.0 s)")
    print(f"Overall:         {'PASS' if (error_passed and settling_passed) else 'FAIL'}")
    print(f"{'='*70}\n")

    #### Save the simulation results ###########################
    # logger.save()
    # logger.save_as_csv("pid") # Optional CSV save

    #### Plot the simulation results ###########################
    if plot:
        logger.plot()


if __name__ == "__main__":
    #### Define and parse (optional) arguments for the script ##
    parser = argparse.ArgumentParser(description='Helix flight script using CtrlAviary and DSLPIDControl')
    parser.add_argument('--drone',              default=DEFAULT_DRONES,     type=DroneModel,    help='Drone model (default: CF2X)', metavar='', choices=DroneModel)
    parser.add_argument('--num_drones',         default=DEFAULT_NUM_DRONES,          type=int,           help='Number of drones (default: 3)', metavar='')
    parser.add_argument('--physics',            default=DEFAULT_PHYSICS,      type=Physics,       help='Physics updates (default: PYB)', metavar='', choices=Physics)
    parser.add_argument('--gui',                default=DEFAULT_GUI,       type=str2bool,      help='Whether to use PyBullet GUI (default: True)', metavar='')
    parser.add_argument('--record_video',       default=DEFAULT_RECORD_VISION,      type=str2bool,      help='Whether to record a video (default: False)', metavar='')
    parser.add_argument('--plot',               default=DEFAULT_PLOT,       type=str2bool,      help='Whether to plot the simulation results (default: True)', metavar='')
    parser.add_argument('--user_debug_gui',     default=DEFAULT_USER_DEBUG_GUI,      type=str2bool,      help='Whether to add debug lines and parameters to the GUI (default: False)', metavar='')
    parser.add_argument('--obstacles',          default=DEFAULT_OBSTACLES,       type=str2bool,      help='Whether to add obstacles to the environment (default: True)', metavar='')
    parser.add_argument('--simulation_freq_hz', default=DEFAULT_SIMULATION_FREQ_HZ,        type=int,           help='Simulation frequency in Hz (default: 240)', metavar='')
    parser.add_argument('--control_freq_hz',    default=DEFAULT_CONTROL_FREQ_HZ,         type=int,           help='Control frequency in Hz (default: 48)', metavar='')
    parser.add_argument('--duration_sec',       default=DEFAULT_DURATION_SEC,         type=int,           help='Duration of the simulation in seconds (default: 5)', metavar='')
    parser.add_argument('--output_folder',     default=DEFAULT_OUTPUT_FOLDER, type=str,           help='Folder where to save logs (default: "results")', metavar='')
    parser.add_argument('--colab',              default=DEFAULT_COLAB, type=bool,           help='Whether example is being run by a notebook (default: "False")', metavar='')
    ARGS = parser.parse_args()

    run(**vars(ARGS))

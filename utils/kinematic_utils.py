##########################################
# Kimematic utilitis
#Author: https://github.com/fvilmos
##########################################

import numpy as np

def kinematic_bicycle(state, speed, steering, gear, wheelbase, dt):
    """
    Updates the car state using the simplified Kinematic Bicycle Model.
    v is negative in reverse gear, driving the vehicle backward.

    Patameters:
    -----------
    :state: location and orientation [x,y,theta]
    :speed: max speed alloved [m/s]
    :steering: steering angle [rad]
    :gear: direction 1,-1 - FW/Back [float]
    :wheelbase: distance between front rear axels [float, m]
    :dt: measurement time [float, time]
    """
    x, y, theta = state

    # positive forward, negative backward
    v = speed * gear

    # compute discrete next position, based on velocity and time
    dx = v * np.cos(theta) * dt
    dy = v * np.sin(theta) * dt

    # turning geometry
    d_theta = (v / wheelbase) * np.tan(steering) * dt

    # compute new location , orientation
    return [x + dx, y + dy, theta + d_theta]

def get_pure_pursuit_target(state, path, current_idx, lookahead_distance):
    """
    finds the lookahead target point

    Patameters:
    -----------
    :state: vehicle position orientation [x,y,ori]
    :path: list of waypoints [list[x,y,ori]]
    :current_idx: current waypoint index [int]
    :lookahead_distance: distance of scan ahed [m]
    """
    #wp, wp_index = path[-1], len(path) - 1
    wp, wp_index = -1, -1
    x, y, _ = state

    # search forward along the remaining path segments
    for i in range(current_idx, len(path)):
      dist = np.hypot(path[i, 0] - x, path[i, 1] - y)
      
      # get waipoint and index at the desired distance
      if dist >= lookahead_distance:
        wp, wp_index = path[i], i
        break
    if wp_index == -1:
      wp, wp_index = path[-1], len(path) - 1
    return wp, wp_index

def calculate_steering(state, target_point, wheelbase):
    """
    Calculates steering angle using the target from Pure Pursuit
    
    Patameters:
    -----------
    :state: vehicle position and orientation [x,y,ori]
    :target_point: target got from pur pursuit [x,y,ori]
    :wheelbase: wheel base [m]

    Returns:
    --------
    wheel position [rad]:
    """
    ret = 0.0
    x, y, theta = state
    dx = target_point[0] - x
    dy = target_point[1] - y

    # transform target point to the vehicle local frame
    local_x = dx * np.cos(theta) + dy * np.sin(theta)
    local_y = dy * np.cos(theta) - dx * np.sin(theta)

    ld = np.hypot(local_x, local_y)

    # round up 1 cm to 0.
    if ld > 0.001:
        ret = np.arctan2(2.0 * wheelbase * local_y, ld**2)

    return ret


def densify_waypoints(waypoints, steps=100):
    """
    transform a discrete waypoint path to a densified path.
    Used by the pure pursuit, to find the lookahead points.
    Patameters:
    -----------
    :waypoints: list of positions and orientations [x,y,yaw,gear]
    :steps: defines sampling resolution

    Returns:
    --------
    numpy array of densified waypoints with columns [x, y, yaw, gear]
    """
    dense_path = []
    for idx in range(len(waypoints)-1):

        xs    = np.linspace(waypoints[idx][0], waypoints[idx+1][0], steps)
        ys    = np.linspace(waypoints[idx][1], waypoints[idx+1][1], steps)
        # Interpolate heading; gear comes from the target waypoint
        yaws  = np.linspace(waypoints[idx][2], waypoints[idx+1][2], steps)
        gears = np.full(steps, waypoints[idx+1][3])
        segment = np.column_stack((xs, ys, yaws, gears))
        dense_path.append(segment if idx == 0 else segment[1:])

    dense_path = np.vstack(dense_path)
    return dense_path

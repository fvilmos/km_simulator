##########################################
# Kimematic utilitis
#Author: https://github.com/fvilmos
##########################################
import numpy as np

class LidarSimulator:
    """
    Creats an occupancy map, based on the input obstacles.
    Resolution and max detectable distance cen be configured.
    """
    def __init__(self, num_beams=360, max_range=15.0, fill_max_range=False):
        self.num_beams = num_beams
        self.max_range = max_range
        self.fill_max_range = fill_max_range
        self.angles = np.linspace(0, 2 * np.pi, num_beams, endpoint=False)

    def get_scan(self, ego_pose, obstacles):
        """
        Vectorized LiDAR simulation using NumPy.
        """
        if not obstacles:
            if self.fill_max_range == True:
                ret = np.full(self.num_beams, self.max_range)
            else:
                ret = np.full(self.num_beams, 0.0)

            return ret

        x, y, yaw = ego_pose

        scan = np.full(self.num_beams, 0.0)
        if self.fill_max_range == True:
            scan = np.full(self.num_beams, self.max_range)

        # Beam directions
        beam_angles = yaw + self.angles
        dx = np.cos(beam_angles)
        dy = np.sin(beam_angles)

        # Prepare obstacles as arrays: [N, 4] -> ox, oy, ow, oh
        obs_arr = np.array(obstacles)
        ox, oy, ow, oh = obs_arr[:,0], obs_arr[:,1], obs_arr[:,2], obs_arr[:,3]

        # Distance steps
        dists = np.linspace(0.1, self.max_range, 50)

        # Project all points: [beams, steps]
        px = x + dx[:, np.newaxis] * dists[np.newaxis, :]
        py = y + dy[:, np.newaxis] * dists[np.newaxis, :]

        # Check all points against all obstacles using broadcasting
        in_x = np.abs(px[:, :, np.newaxis] - ox) <= ow / 2
        in_y = np.abs(py[:, :, np.newaxis] - oy) <= oh / 2
        hits = in_x & in_y # [B, S, O]

        # For each beam, find the first step that hit ANY obstacle
        any_hit_at_step = np.any(hits, axis=2) # [B, S]
        hit_indices = np.argmax(any_hit_at_step, axis=1) # Returns first index

        has_hit = np.any(any_hit_at_step, axis=1)
        scan[has_hit] = dists[hit_indices[has_hit]]

        return scan
    
def generate_complex_obstacles(goal, car_dims=[2.0,4.5], map_dims=[-25,25]):
    """
    Generated cars, snaller objects and walls
    """
    obstacles = []

    # generate obstacles, "cars"
    for rx in [-10, 10]:
        for ry in range(-20, 21, 5):
            # protect goal
            if np.sqrt((rx - goal[0])**2 + (ry - goal[1])**2) < 3.0:
                continue
            # protect center
            if np.abs(rx) <= car_dims[0]+0.2 or np.abs(ry) <= car_dims[1]+0.2:
                continue

            if np.random.random() > 0.3:
                obstacles.append((rx, ry, np.random.choice([1.2, 3.5, 4.5]), np.random.choice([2.0, 2.5, 1.1])))
    
    # generate walls, small objects
    for _ in range(np.random.randint(2, 6)):
        type = np.random.random()
        ox, oy = np.random.uniform(map_dims[0], map_dims[1]), np.random.uniform(map_dims[0], map_dims[1])
        
        # protect goal
        if np.sqrt((ox - goal[0])**2 + (oy - goal[1])**2) < 3.0: 
            continue
        
        # protect center
        if np.abs(ox) <= car_dims[0]+0.2 or np.abs(oy) <= car_dims[1]+0.2:
            continue
        if type < 0.3: obstacles.append((ox, oy, 0.3, 0.3))
        elif type < 0.6: 
            w, h = (10.0, 0.5) if np.random.random() > 0.5 else (0.5, 10.0)
            obstacles.append((ox, oy, w, h))
        else: obstacles.append((ox, oy, np.random.uniform(1, 4), np.random.uniform(1, 4)))
    return obstacles


def convert_scan_to_cart(scan,nr_lidar_beams=360, min_threshold=0.001):
    """
    Convert polar occupancy map to cartezian

    Patameters:
    -----------
    :scan: numpy array of a lidar scan [ranges]
    :nr_lidar_beams: int, number of liadar beams per revolution [360 by default, 1 degrees resolution]
    :min_threshold: masks the nearby points, like in the certer and removes them

    Returns:
    -----------
    x,y - coordonates
    """
  
    # convert to polar
    theta = np.radians(np.linspace(0, nr_lidar_beams, len(scan), endpoint=False))

    # remove near detections
    if min_threshold > 0.0:
      mask = scan > min_threshold
      scan = scan[mask]
      theta = theta[mask]

    # polar to cart
    # x = r * cos(ang)
    # y = r * sin (ang)
    x = scan * np.cos(theta)
    y = scan * np.sin(theta)
    return x, y

def project_lidar_to_local(state, global_obstacles):
    """
    project lidear points to ego local coordinates

    Patameters:
    -----------
    :state: prosition and orientation [list of carthesion positions, x,y]
    :global_obstacles: list of obstacles [boject coordinates, x1,y1,x2,y2]
    """
    x, y, theta = state
    local_points = []
    cos_t, sin_t = np.cos(theta), np.sin(theta)
    for obs_x, obs_y in global_obstacles:
        dx, dy = obs_x - x, obs_y - y

        # project points to the new position
        lx = dx * cos_t + dy * sin_t
        ly = dy * cos_t - dx * sin_t

        if np.hypot(lx, ly) <= 20.0:
           local_points.append([lx, ly])
    return np.array(local_points) if len(local_points) > 0 else np.empty((0, 2))

def transform_points(points, new_location):
    """
    Transform a set of potints to a new location

    Patameters:
    -----------
    :points: - 2D numpy array of points
    :new_location: - whre to project the points

    Returns:
    --------
    new roated and translated points
    """
    x,y,theta = new_location

    # projections
    cos_t, sin_t = np.cos(theta), np.sin(theta)

    # rotation matrix
    R = np.array([
        [cos_t, -sin_t],
        [sin_t, cos_t]
    ])

    # apply rotation + translation    
    return (R @ points.T).T + np.array([x, y])

def find_path_collisions(waypoints, lidar_points, circle_radisus=1.15, circle_offset=1.5):
    """
    Identifies exact collision locations between a vehicle path and 2D LiDAR data.

    Parameters:
    -----------
    waypoints : list or numpy array of shape (N, 3) -> [x, y, theta]
    lidar_points : list or numpy array of shape (M, 2) -> [x, y] of detected obstacles
    circle_radisus : radius of the circles that estimate the body of the car [meter]
    circle_offset : offset of the cricles from the center of the car [meter]

    Returns:
    --------
    collisions : list of dicts
        Each dict contains:
        - 'waypoint_index': The index of the path waypoint that caused a collision.
        - 'waypoint_coords': The [x, y, theta] coordinates of that waypoint.
        - 'lidar_index': The index of the LiDAR point that was hit.
        - 'lidar_coords': The [x, y] coordinates of the obstacle.
    """
    waypoints = np.array(waypoints)
    lidar_points = np.array(lidar_points)

    x = waypoints[:, 0]
    y = waypoints[:, 1]
    theta = waypoints[:, 2]

    cos_t = np.cos(theta)
    sin_t = np.sin(theta)

    # global circle centers for every waypoint
    front_c = np.vstack((x + circle_offset * cos_t, y + circle_offset * sin_t)).T
    mid_c   = np.vstack((x, y)).T
    rear_c  = np.vstack((x - circle_offset * cos_t, y - circle_offset * sin_t)).T

    collisions = []

    # distance check per waypoint index
    for idx in range(len(waypoints)):
        
        # circle centers
        car_circles = np.vstack((front_c[idx], mid_c[idx], rear_c[idx])) # Shape: (3, 2)

        # Calculate distance from circles to LiDAR points
        distances = np.linalg.norm(lidar_points[None, :, :] - car_circles[:, None, :], axis=2)

        # Find where distance is less than circle radius
        _, hit_lidar_indices = np.where(distances < circle_radisus)

        # unique filter
        unique_hit_lidar_indices = np.unique(hit_lidar_indices)

        # save collisions found
        for lidar_idx in unique_hit_lidar_indices:
            if (lidar_points[lidar_idx].tolist()[0] != 0.0) and (lidar_points[lidar_idx].tolist()[1] != 0.0):
                collisions.append({
                    'waypoint_index': idx,
                    'waypoint_coords': waypoints[idx].tolist(),
                    'lidar_index': lidar_idx,
                    'lidar_coords': lidar_points[lidar_idx].tolist()
                })
    return collisions

def collision_detected(waypoints, lidar_points, circle_radius=1.15, circle_offset=1.5):
    """
    Identifies collision vehicle path and 2D LiDAR data.
    Uses a simplified 3 cricle model to check for the full body collision.

    Parameters:
    -----------
    waypoints : list or numpy array of shape (N, 3) -> [x, y, theta]
    lidar_points : list or numpy array of shape (M, 2) -> [x, y] of detected obstacles
    circle_radisus : radius of the circles that estimate the body of the car [meter]
    circle_offset : offset of the cricles from the center of the car [meter]

    Returns:
    --------
    True if collision detected, else False
    """
    waypoints = np.array(waypoints)
    lidar_points = np.array(lidar_points)   

    x = waypoints[:, 0]
    y = waypoints[:, 1]
    theta = waypoints[:, 2]

    cos_t = np.cos(theta)
    sin_t = np.sin(theta)

    # global circle centers for every waypoint
    front_c = np.vstack((x + circle_offset * cos_t, y + circle_offset * sin_t)).T
    mid_c   = np.vstack((x, y)).T
    rear_c  = np.vstack((x - circle_offset * cos_t, y - circle_offset * sin_t)).T

    collision_detected = False

    # distance check per waypoint index
    for idx in range(len(waypoints)):
        
      # circle centers
      car_circles = np.vstack((front_c[idx], mid_c[idx], rear_c[idx])) # Shape: (3, 2)
      
      # calculate distance from circles to LiDAR points
      distances = np.linalg.norm(lidar_points[None, :, :] - car_circles[:, None, :], axis=2)
      
      # find where the distance is less than circle radius
      _, hit_lidar_indices = np.where(distances < circle_radius)

      if len(hit_lidar_indices) > 0:
        collision_detected = True
        break
    return collision_detected

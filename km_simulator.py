import marimo

__generated_with = "0.23.9"
app = marimo.App(width="medium")


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    # Kinematic model simulator for parking

    Visialize a simple kinematic bycicle model, that follows a path with Reed-Sweep segments.
    Gear direction is considered, collision detection integrated.


    Author: https://github.com/fvilmos
    """)
    return


@app.cell
def _():
    import marimo as mo
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import matplotlib.patches as patches
    import numpy as np
    from utils.kinematic_utils import kinematic_bicycle,calculate_steering,densify_waypoints,get_pure_pursuit_target
    from utils.projection_utils import LidarSimulator,convert_scan_to_cart,find_path_collisions,generate_complex_obstacles,project_lidar_to_local,transform_points
    import rsplan

    return (
        LidarSimulator,
        calculate_steering,
        convert_scan_to_cart,
        densify_waypoints,
        find_path_collisions,
        generate_complex_obstacles,
        get_pure_pursuit_target,
        kinematic_bicycle,
        mo,
        np,
        patches,
        plt,
        project_lidar_to_local,
        rsplan,
        transform_points,
    )


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## Parameters
    """)
    return


@app.cell
def _(np):
    NUM_LIDAR_BEAMS = 360
    START = (0.0,0.0,np.pi/2)
    GOAL = (-10.2,10.5,-np.pi/2)
    TURN_RADIUS = 5.5
    EGO_WIDTH = 2.0
    EGO_LENGHT = 4.5
    WHEELBASE = 2.5      
    MAX_STEER = np.radians(35)  
    DT = 0.1
    LOOKAHEAD_DIST = 0.5
    SPEED = 2.0
    return (
        DT,
        EGO_LENGHT,
        EGO_WIDTH,
        GOAL,
        LOOKAHEAD_DIST,
        MAX_STEER,
        NUM_LIDAR_BEAMS,
        SPEED,
        START,
        TURN_RADIUS,
        WHEELBASE,
    )


@app.cell
def _(
    GOAL,
    LidarSimulator,
    NUM_LIDAR_BEAMS,
    START,
    TURN_RADIUS,
    convert_scan_to_cart,
    densify_waypoints,
    generate_complex_obstacles,
    np,
    rsplan,
):
    # create Lidar scan
    lo = LidarSimulator(NUM_LIDAR_BEAMS, max_range=20.0)
    obstacles = generate_complex_obstacles(GOAL)
    scan = lo.get_scan(ego_pose=START,obstacles=obstacles)
    x,y = convert_scan_to_cart(scan, 360)

    # create obstacle point cloud
    obst = np.column_stack([x,y])
    obst = obst[np.all(obst != 0, axis=1)]

    # generate a Reed-Sweep path
    path = rsplan.planner.path((0,0,np.pi/2), GOAL, TURN_RADIUS, 0.0, 0.5)
    wp_list = np.array([[w.x,w.y,w.yaw, w.driving_direction] for w in path.waypoints()])

    # Generate a sequential discrete path, note: path elements are [x,y,theta, gear]
    dense_path = densify_waypoints(waypoints=wp_list, steps=5)
    return dense_path, obst, scan, wp_list


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## Animation (use slidebar below)
    """)
    return


@app.cell
def _(dense_path, mo):
    slider = mo.ui.slider(start=0,stop=len(dense_path)-1)
    return (slider,)


@app.cell
def _(
    DT,
    EGO_LENGHT,
    EGO_WIDTH,
    GOAL,
    LOOKAHEAD_DIST,
    MAX_STEER,
    SPEED,
    WHEELBASE,
    calculate_steering,
    convert_scan_to_cart,
    dense_path,
    find_path_collisions,
    get_pure_pursuit_target,
    kinematic_bicycle,
    np,
    obst,
    patches,
    plt,
    project_lidar_to_local,
    scan,
    slider,
    transform_points,
    wp_list,
):
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 5))

    # Global Map View
    ax1.set_title("Global Map View")
    ax1.plot(dense_path[:, 0], dense_path[:, 1], 'k--', alpha=0.5, label='Path')
    ax1.scatter(obst[:, 0], obst[:, 1], color='green', marker='.', s=10, label='Obstacles')
    ax1.scatter(GOAL[0], GOAL[1], color='red', marker='X', s=100, label='Goal')
    ax1.arrow(GOAL[0], GOAL[1], np.cos(GOAL[2]), np.sin(GOAL[2]), width=0.3)

    # Initialize car footprint polygon, assume state (x,y) is in the middle of the car
    rear_overhang = EGO_LENGHT/2
    front_overhang = EGO_LENGHT - rear_overhang
    half_width = EGO_WIDTH / 2.0

    # Local footprint vertices
    fp_local = np.array([
        [-rear_overhang, -half_width],
        [front_overhang, -half_width],
        [front_overhang, half_width],
        [-rear_overhang, half_width]
    ])

    car_box = patches.Polygon(fp_local, closed=True, color='blue', alpha=0.3, label='Vehicle')
    ax1.add_patch(car_box)

    car_dot, = ax1.plot([], [], 'bo', markersize=8, label='Car')
    car_arrow = ax1.quiver(0, 0, 0, 0, color='blue', scale=15)
    target_dot, = ax1.plot([], [], 'go', label='Target')
    ax1.set_xlim(-20, 20)
    ax1.set_ylim(-20, 20)
    ax1.grid(True)


    # Local LiDAR Frame View
    ax2.set_title("Ego-Centric View")
    lidar_scatter = ax2.scatter([], [], color='green', marker='.', s=10, label='Detected')

    ax2.plot([-EGO_WIDTH/2, EGO_WIDTH/2, EGO_WIDTH/2, -EGO_WIDTH/2, -EGO_WIDTH/2], [-EGO_LENGHT/2, -EGO_LENGHT/2, EGO_LENGHT/2, EGO_LENGHT/2, -EGO_LENGHT/2], 'b-', label='Vehicle Frame')
    ax2.quiver(0, 0, 0, 1, color='blue', scale=15)

    ax2.set_xlim(-20, 20)
    ax2.set_ylim(-20, 20)
    ax2.grid(True)
    ax2.legend()

    # Simulation Logic: Integrate the car state from start up to the current slider index
    car_state = [wp_list[0][0], wp_list[0][1], wp_list[0][2]]

    current_idx = 0
    for i in range(slider.value):    
        if np.linalg.norm(np.array(car_state[0:2])- GOAL[0:2]) >= LOOKAHEAD_DIST:
            # Target node and its index
            target_node, current_idx = get_pure_pursuit_target(car_state, dense_path, current_idx, LOOKAHEAD_DIST)

            # Use gear from the target, [x,y,theta, gear]
            current_gear = target_node[3]
            steer = np.clip(calculate_steering(car_state, target_node, WHEELBASE), -MAX_STEER, MAX_STEER)
            car_state = kinematic_bicycle(car_state, SPEED, steer, current_gear, WHEELBASE, DT)
        else:
            car_state = GOAL

    # Render current state
    xc, yc, thetac = car_state
    car_dot.set_data([xc], [yc])
    car_arrow.set_offsets([xc, yc])
    car_arrow.set_UVC(np.cos(thetac), np.sin(thetac))

    fp_transformed = transform_points(fp_local, car_state)
    car_box.set_xy(fp_transformed)

    # Identify target for the next step to visualize it
    if current_idx < len(dense_path):
        target_node, _ = get_pure_pursuit_target(car_state, dense_path, current_idx, LOOKAHEAD_DIST)
    target_dot.set_data([target_node[0]], [target_node[1]])

    # handle ego cerntric projections
    local_lidar = project_lidar_to_local(np.array(car_state) + np.array([0,0,-np.pi/2]), obst)
    if local_lidar.shape[0] > 0:
       lidar_scatter.set_offsets(local_lidar)
    else:
       lidar_scatter.set_offsets(np.empty((0, 2)))

    _x,_y = convert_scan_to_cart(scan, 360)
    _collisions = find_path_collisions(wp_list, np.column_stack([_x,_y]))
    _cp = np.array([_c['lidar_coords'] for _c in _collisions])

    if len(_cp) > 0:
        ax1.scatter(_cp[:,0], _cp[:,1], color='red', s=30, label="Collision")
    ax1.legend()
    fig
    return


@app.cell
def _(mo, slider):
    mo.hstack([slider, mo.md(f"Has value: {slider.value}")])
    return


@app.cell
def _():
    return


if __name__ == "__main__":
    app.run()

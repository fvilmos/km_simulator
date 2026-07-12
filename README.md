# Parking lot simulator with vehicle kinematics

This project implements car dynamics in a simulated parking lot where objects are represented as simple 2D boxes of random dimensions. The simulation uses a simple bicycle model [1] that moves between waypoints. These waypoints are provided by a Reeds-Shepp [3] curve generator that defines the path between the starting point and the goal. The sparse waypoints are then densified for a pure pursuit function that samples points from the dense path, applies the kinematic model, and estimates the next step.

To get real-time feedback from the environment and obstacles, a virtual sensor simulates LiDAR-like behavior, providing a 360-degree scan. Helper functions test if the path is collision free.

The notebook uses Marimo [2] interactive tools, providing the ability to visualize every step of the vehicle. Run the notebook, use the slider to inspect the state.

<p align="center"> 
    <img src="assets/km_path.gif" alt="640">
</p>

#### Prerequisites

Install ```pip install rsplan```

#### Resources
1. [Bicycle and motorcycle dynamics](https://en.wikipedia.org/wiki/Bicycle_and_motorcycle_dynamics)
2. [marimo - reactive python notebook](https://github.com/marimo-team/marimo)
3. [From Reeds-Shepp’s paths to continuous curvature pathPart I: transition schemes &algorithms](https://shadow.merl.com/publications/docs/TR2017-122.pdf)

/Enjoy.

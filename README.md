Dear professor, please find the project and its working code in this working directory. As the group members are not familiar with robot simulation tools like ros2 and gazebo and despite trying to learn it in allotted time, we couldn’t master Simulink enough to do so. We have resorted on brute python coding to comply with the requirements of the project. The report contains a detailed deep dive on the functioning the findings of this exercise.

# Mobile Robot Simulation Project: Kinematics, Planning, and Localization

This repository contains a comprehensive Python implementation for simulating a differential-drive mobile robot. The project allows for the simulation of kinematics, path planning using A*, and probabilistic localization using an Extended Kalman Filter (EKF).

## Team Members

| Name | Roll Number |
| :--- | :--- |
| **Bilal Tariq** | [536705] |
| **Abdul Moiz** | [538347] |
| **Sarmad Tipu** | [538307] |

---

## Project Overview

This project is divided into three distinct tasks, all contained within `mobile_robot_project.py`. The simulation relies on `numpy` for matrix operations and `matplotlib` for real-time animation of the robot's state.

### Dependencies
To run this project, ensure you have the following Python libraries installed:
* `numpy`
* `matplotlib`

```bash
pip install numpy matplotlib
```
How to Run
Execute the main script to trigger the animations for all three tasks sequentially:

`python mobile_robot_project.py`


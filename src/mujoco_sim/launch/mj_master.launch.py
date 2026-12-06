"""MuJoCo counterpart of prairie_control's master_gzlink.launch.py.

Runs the same teleop -> supervisor -> controllers -> mux stack, but against the MuJoCo sim node
instead of Gazebo. The mux already publishes /joint_trajectories, which the sim node subscribes to;
the controllers read /gz_state_observation, so they are remapped to the sim's /mj_state_observation.
"""
import os

from ament_index_python.packages import get_package_share_directory
from launch import LaunchDescription
from launch.actions import DeclareLaunchArgument
from launch.conditions import IfCondition, UnlessCondition
from launch.substitutions import LaunchConfiguration
from launch_ros.actions import Node

# point the controllers at MuJoCo's observations instead of Gazebo's
MJ_OBS_REMAP = [("/gz_state_observation", "/mj_state_observation")]


def generate_launch_description():
    use_joy = LaunchConfiguration("use_joy", default="true")

    prairie_share = get_package_share_directory("prairie_control")
    teleop_config_path = os.path.join(prairie_share, "config/xbox_teleop.yaml")
    keyboard_config_path = os.path.join(prairie_share, "config/keyboard_teleop.yaml")

    return LaunchDescription([
        DeclareLaunchArgument(
            "use_joy",
            default_value="true",
            description="Use joystick input if true; use keyboard input if false"),

        # user input -> /prairie/user_command
        Node(
            package="joy",
            executable="joy_node",
            name="joy_node",
            output="screen",
            condition=IfCondition(use_joy)),
        Node(
            package="prairie_control",
            executable="prairie_teleop",
            name="prairie_teleop",
            output="screen",
            parameters=[teleop_config_path],
            condition=IfCondition(use_joy)),
        Node(
            package="prairie_control",
            executable="prairie_keyboard_teleop",
            name="prairie_keyboard_teleop",
            output="screen",
            parameters=[keyboard_config_path],
            condition=UnlessCondition(use_joy)),

        # mode selection and command multiplexing -> /joint_trajectories
        Node(
            package="prairie_control",
            executable="prairie_supervisor",
            name="prairie_supervisor",
            output="screen",
            parameters=[keyboard_config_path, {"allow_real_walk": False}]),
        Node(
            package="prairie_control",
            executable="prairie_command_mux",
            name="prairie_command_mux",
            output="screen"),

        # controllers, reading MuJoCo observations
        Node(
            package="prairie_control",
            executable="gz_standing",
            name="gz_standing",
            output="screen",
            remappings=MJ_OBS_REMAP),
        Node(
            package="prairie_control",
            executable="gz_policy",
            name="gz_policy",
            output="screen",
            remappings=MJ_OBS_REMAP),
        Node(
            package="prairie_control",
            executable="gz_mirror",
            name="gz_mirror",
            output="screen",
            remappings=MJ_OBS_REMAP),

        # the simulator: /joint_trajectories in, /mj_state_observation out
        Node(
            package="mujoco_sim",
            executable="sim_node",
            name="mujoco_sim_node",
            output="screen"),
    ])

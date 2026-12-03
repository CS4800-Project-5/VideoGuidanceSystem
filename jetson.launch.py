"""
Jetson Orin Nano + ZED camera: the ZED SDK computes depth on the GPU, and the perception node runs
YOLO (TensorRT, FP16), BoT-SORT with appearance features, and re-identification on the GPU too.

Set up once with `bash setup_jetson.sh`, then (in a new terminal):

    jetson-demo                                # same as: ros2 launch ./jetson.launch.py
    jetson-demo camera_model:=zedm             # another ZED model (setup saves yours as the default)
    jetson-demo start_camera:=false            # the ZED is already running (e.g. the mapping stack)
    jetson-demo camera_fps:=30                 # more frames per second, if jtop shows GPU headroom
    jetson-demo model:=yolo11n.pt              # faster, finds fewer far-away people
    jetson-demo record:=true bag_name:=flight1 # also record the camera and results to a rosbag
    jetson-demo show_window:=false             # headless: use the web dashboard

The web dashboard is at http://<jetson-ip>:8080 (the address is printed at start).
Ctrl+C stops everything.
"""

import os
import tempfile

import yaml
from launch import LaunchDescription
from launch.actions import (DeclareLaunchArgument, ExecuteProcess, IncludeLaunchDescription, LogInfo,
                            OpaqueFunction, SetEnvironmentVariable, Shutdown)
from launch.conditions import IfCondition
from launch.launch_description_sources import PythonLaunchDescriptionSource
from launch.substitutions import EnvironmentVariable, LaunchConfiguration

HOME = os.path.expanduser("~")
HERE = os.path.dirname(os.path.realpath(__file__))
VENV_PYTHON = os.path.join(HOME, "yolo_ros2_env", "bin", "python")
NODE = os.path.join(HERE, "yolo_camera_node.py")
ZED_PARAMS = os.path.join(HERE, "zed_params_vgs.yaml")

# Topics of zed-ros2-wrapper 5.1+ (camera_name zed, node zed_node). Older wrappers (<5.1) call the
# color image rgb/image_rect_color: pass camera_topic:=/zed/zed_node/rgb/image_rect_color then.
ZED = "/zed/zed_node/"
RGB_TOPIC = ZED + "rgb/color/rect/image"
DEPTH_TOPIC = ZED + "depth/depth_registered"
RECORD_TOPICS = [RGB_TOPIC, ZED + "rgb/color/rect/camera_info", DEPTH_TOPIC,
                 "/perception/tracks", "/perception/detections", "/perception/track_events", "/rosout"]


def launch_setup(context):
    arg = lambda name: LaunchConfiguration(name).perform(context)   # noqa: E731
    actions = []

    if not os.path.exists(VENV_PYTHON):
        return [LogInfo(msg=f"Python environment not found: {VENV_PYTHON}"),
                LogInfo(msg=f"Run the setup once (needs internet): bash {os.path.join(HERE, 'setup_jetson.sh')}"),
                Shutdown(reason="setup missing")]

    # ---- ZED camera (zed-ros2-wrapper) ----
    if arg("start_camera").lower() == "true":
        try:
            from ament_index_python.packages import get_package_share_directory
            zed_share = get_package_share_directory("zed_wrapper")
        except Exception:
            return [LogInfo(msg="zed_wrapper not found. Run setup_jetson.sh, and open a new terminal "
                                "(it sources ~/zed_ws/install/setup.bash). Or, if the camera is already "
                                "running, add start_camera:=false."),
                    Shutdown(reason="zed_wrapper missing")]
        with open(ZED_PARAMS) as f:
            params = yaml.safe_load(f)
        general = params["/**"]["ros__parameters"]["general"]
        fps = float(arg("camera_fps"))
        general["pub_frame_rate"] = min(fps, float(general["grab_frame_rate"]))
        override = os.path.join(tempfile.gettempdir(), "vgs_zed_params.yaml")
        with open(override, "w") as f:
            yaml.safe_dump(params, f)
        actions.append(IncludeLaunchDescription(
            PythonLaunchDescriptionSource(os.path.join(zed_share, "launch", "zed_camera.launch.py")),
            launch_arguments={"camera_model": arg("camera_model"),
                              "ros_params_override_path": override}.items(),
        ))

    # ---- Perception node ----
    show_window = arg("show_window")
    if show_window == "auto":
        show_window = "true" if os.environ.get("DISPLAY") else "false"
    params = {
        "camera_topic": arg("camera_topic"),
        "depth_topic": arg("depth_topic"),
        "camera_qos": "reliable",
        "process_every": "1",
        "model": arg("model"),
        "imgsz": arg("imgsz"),
        "device": arg("device"),
        "engine": arg("engine"),
        "conf": "0.1",
        "tracker": os.path.join(HERE, "botsort_jetson.yaml"),
        "tracker_reid": arg("tracker_reid"),
        "min_hits": arg("min_hits"),
        "stale_timeout": arg("stale_timeout"),
        "reid": arg("reid"),
        "reid_threshold": arg("reid_threshold"),
        "show_window": show_window,
        "web_port": arg("web_port") if arg("web").lower() == "true" else "0",
        "log_csv": arg("log_csv"),
    }
    cmd = [VENV_PYTHON, NODE, "--ros-args"]
    for key, value in params.items():
        if value != "":   # an empty value is not a valid ROS parameter on the command line
            cmd += ["-p", f"{key}:={value}"]
    actions.append(ExecuteProcess(cmd=cmd, cwd=HERE, output="screen", emulate_tty=True,
                                  # Stop the whole launch if the node exits (e.g. Q in the window).
                                  on_exit=Shutdown(reason="perception node stopped")))

    actions.append(ExecuteProcess(cmd=["ros2", "bag", "record", *RECORD_TOPICS, "-o", arg("bag_name")],
                                  output="screen", condition=IfCondition(arg("record"))))
    return actions


def generate_launch_description():
    return LaunchDescription([
        DeclareLaunchArgument("camera_model", default_value=EnvironmentVariable("ZED_MODEL", default_value="zed2i"),
                              description="ZED model: zed, zedm, zed2, zed2i, zedx, zedxm, ... "
                                          "(default: $ZED_MODEL, saved by setup_jetson.sh)"),
        DeclareLaunchArgument("start_camera", default_value="true",
                              description="Start the ZED wrapper. 'false' if it is already running"),
        DeclareLaunchArgument("camera_fps", default_value="15",
                              description="Frames per second the ZED publishes (at most 30)"),
        DeclareLaunchArgument("camera_topic", default_value=RGB_TOPIC),
        DeclareLaunchArgument("depth_topic", default_value=DEPTH_TOPIC),
        DeclareLaunchArgument("model", default_value="yolo11s.pt",
                              description="YOLO weights in the repo folder; the TensorRT engine built "
                                          "by setup_jetson.sh is used automatically"),
        DeclareLaunchArgument("imgsz", default_value="640",
                              description="YOLO input size (the engine is built for one size)"),
        DeclareLaunchArgument("device", default_value="auto", description="auto | cuda:0 | cpu"),
        DeclareLaunchArgument("engine", default_value="auto",
                              description="TensorRT: auto (use if built) | true (build if missing) | false"),
        DeclareLaunchArgument("tracker_reid", default_value="auto",
                              description="BoT-SORT uses appearance features: auto (on the GPU) | true | false"),
        DeclareLaunchArgument("min_hits", default_value="3",
                              description="Frames in a row before a person gets an ID"),
        DeclareLaunchArgument("stale_timeout", default_value="3.0",
                              description="Seconds out of view before 'left' is reported"),
        DeclareLaunchArgument("reid", default_value="true",
                              description="Recognize returning people by appearance, with no time limit"),
        DeclareLaunchArgument("reid_threshold", default_value="-1",
                              description="Similarity needed for the same person; -1 = model default (0.65)"),
        DeclareLaunchArgument("show_window", default_value="auto",
                              description="OpenCV window: auto (if a screen is attached) | true | false"),
        DeclareLaunchArgument("web", default_value="true", description="Serve the web dashboard"),
        DeclareLaunchArgument("web_port", default_value="8080"),
        DeclareLaunchArgument("record", default_value="false",
                              description="Record camera, depth and results with rosbag2"),
        DeclareLaunchArgument("bag_name", default_value="vgs_flight"),
        DeclareLaunchArgument("log_csv", default_value="",
                              description="Write every detection and event to this CSV file"),
        DeclareLaunchArgument("localhost_only", default_value="false",
                              description="'true' keeps ROS 2 topics on the Jetson (not visible to a laptop)"),
        SetEnvironmentVariable("ROS_LOCALHOST_ONLY", "1", condition=IfCondition(LaunchConfiguration("localhost_only"))),
        OpaqueFunction(function=launch_setup),
    ])

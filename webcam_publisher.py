import argparse

import cv2
import rclpy
from cv_bridge import CvBridge
from rclpy.qos import qos_profile_sensor_data
from sensor_msgs.msg import Image


def main():
    parser = argparse.ArgumentParser()

    parser.add_argument("--camera-index", type=int, default=0)
    args = parser.parse_args()

    # Use Ubuntu's Video4Linux backend to open the webcam.
    camera = cv2.VideoCapture(args.camera_index, cv2.CAP_V4L2)
    if not camera.isOpened():
        camera.release()
        parser.exit(1, f"Could not open /dev/video{args.camera_index}\n")

    rclpy.init()
    node = rclpy.create_node("webcam_publisher")

    # Send frames to the same ROS topic the YOLO tracker listens to.
    # For live video, getting a fresh frame matters more than retrying a dropped one.
    publisher = node.create_publisher(
        Image, "/webcam/image_raw", qos_profile_sensor_data
    )
    bridge = CvBridge()

    def publish_frame():
        success, frame = camera.read()
        if not success:
            # Limit repeated warnings so a camera issue doesn't flood the terminal.
            node.get_logger().warning(
                "Could not read a webcam frame.", throttle_duration_sec=5
            )
            return

        # Convert the OpenCV frame into a ROS image and mark when it was read.
        message = bridge.cv2_to_imgmsg(frame, encoding="bgr8")
        message.header.stamp = node.get_clock().now().to_msg()
        message.header.frame_id = "webcam"
        publisher.publish(message)

    # Try to read 15 frames per second. Actual FPS depends on the camera and VM.
    node.create_timer(1.0 / 15, publish_frame)
    node.get_logger().info("Publishing webcam frames to /webcam/image_raw")

    try:
        # Keep the ROS node running so the timer can keep sending frames.
        rclpy.spin(node)
    except (KeyboardInterrupt, rclpy.executors.ExternalShutdownException):
        pass
    finally:
        # Free the webcam so it can be opened again after Ctrl+C.
        camera.release()
        node.destroy_node()
        rclpy.try_shutdown()


if __name__ == "__main__":
    main()

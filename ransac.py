# Student name: 

import math
import numpy as np
import rclpy
from rclpy.node import Node

from geometry_msgs.msg import Point, Pose, Quaternion, Twist, Vector3, PoseStamped, TransformStamped
from std_msgs.msg import String, Float32
from nav_msgs.msg import Odometry
from sensor_msgs.msg import Imu, LaserScan
import matplotlib.pyplot as plt
import time
from tf2_msgs.msg import TFMessage
from copy import copy
from visualization_msgs.msg import Marker
from utils import *

# Further info:
# On markers: http://wiki.ros.org/rviz/DisplayTypes/Marker
# Laser Scan message: http://docs.ros.org/en/melodic/api/sensor_msgs/html/msg/LaserScan.html

class CodingExercise3(Node):
   

    
    def __init__(self):
        super().__init__('CodingExercise3')

        self.ranges = [] # lidar measurements
        self.inlier_threshold = 0.1  # Reduced for better line fitting
        self.num_iterations = 10000
        self.min_segment_points = 20  # Minimum points in segment to fit a line
        self.max_line_length = 10.0  # Maximum allowed line length in meters

        # Store robot pose
        self.robot_x = 0.0
        self.robot_y = 0.0
        self.robot_yaw = 0.0

        self.point_list = [] # A list of points to draw lines (accumulated map)
        self.line = Marker()
        self.line_marker_init(self.line)


        # Ros subscribers and publishers
        self.subscription_ekf = self.create_subscription(Odometry, 'terrasentia/ekf', self.callback_ekf, 10)
        self.subscription_scan = self.create_subscription(LaserScan, 'terrasentia/scan', self.callback_scan, 10)
        self.pub_lines = self.create_publisher(Marker, 'lines', 10)
        self.timer_draw_line_example = self.create_timer(0.1, self.draw_line_example_callback)

    
    def callback_ekf(self, msg):
        # You will need this function to read the translation and rotation of the robot with respect to the odometry frame
        self.robot_x = msg.pose.pose.position.x
        self.robot_y = msg.pose.pose.position.y
        qx = msg.pose.pose.orientation.x
        qy = msg.pose.pose.orientation.y
        qz = msg.pose.pose.orientation.z
        qw = msg.pose.pose.orientation.w

        # Convert quaternion to yaw
        self.robot_yaw = self.quaternion_to_yaw(qx, qy, qz, qw)

   
    def callback_scan(self, msg):
        self.ranges = np.array(msg.ranges) # Lidar measurements as numpy array

        # Process the lidar scan with Euclidean distance-based segmentation
        # jump_threshold: spatial distance to split segments
        # max_segment_size: force split after this many points
        segmented_scans = segment_lidar(self.ranges,
                                        jump_threshold=0.3,  # 30cm spatial jump
                                        min_range=0.5,
                                        max_range=12.0,
                                        max_segment_size=30)  # Max 30 consecutive points per segment
        print(f"Number of segments found: {len(segmented_scans)}")

        # Don't clear point_list - accumulate lines for mapping
        # self.point_list = []  # Remove this to build a complete map

        for segment_idx in segmented_scans:
            # Filter: Skip segments with too few points
            if len(segment_idx) < self.min_segment_points:
                continue

            segment_ranges = self.ranges[segment_idx]
            x, y = polar_to_cartesian(segment_ranges)
            start_point, end_point = ransac(x, y, self.num_iterations, self.inlier_threshold)

            # Calculate line length
            line_length = np.sqrt((end_point[0] - start_point[0])**2 + (end_point[1] - start_point[1])**2)

            # Filter: Skip lines that are too long (likely errors)
            if line_length > self.max_line_length:
                print(f"Skipping line (too long: {line_length:.2f}m)")
                continue

            # Filter: Skip very short lines (noise)
            if line_length < 0.5:
                print(f"Skipping line (too short: {line_length:.2f}m)")
                continue

            print(f"Segment with {len(segment_idx)} points: line length {line_length:.2f}m")

            # Transform endpoints from robot frame to global odom frame
            x0_global, y0_global = self.transform_to_global(start_point[0], start_point[1])
            x1_global, y1_global = self.transform_to_global(end_point[0], end_point[1])

            # Convert to Point objects in global frame
            p0 = Point()
            p0.x, p0.y, p0.z = x0_global, y0_global, 0.0

            p1 = Point()
            p1.x, p1.y, p1.z = x1_global, y1_global, 0.0

            self.point_list.append(copy(p0))
            self.point_list.append(copy(p1))

        # Update marker and publish once
        self.line.points = self.point_list
        print(f"Publishing {len(self.point_list)} points ({len(self.point_list)//2} lines)")
        self.pub_lines.publish(self.line)

    def quaternion_to_yaw(self, x, y, z, w):
        """Convert quaternion to yaw angle"""
        siny_cosp = 2 * (w * z + x * y)
        cosy_cosp = 1 - 2 * (y * y + z * z)
        return math.atan2(siny_cosp, cosy_cosp)

    def transform_to_global(self, x_local, y_local):
        """Transform point from robot frame to global odom frame"""
        x_global = self.robot_x + x_local * math.cos(self.robot_yaw) - y_local * math.sin(self.robot_yaw)
        y_global = self.robot_y + x_local * math.sin(self.robot_yaw) + y_local * math.cos(self.robot_yaw)
        return x_global, y_global

    def draw_line_example_callback(self):
        # Here is just a simple example on how to draw a line on rviz using line markers. Feel free to use any other method
        p0 = Point()
        p0.x = 0.0
        p0.y = 0.0
        p0.z = 0.0

        p1 = Point()
        p1.x = 1.0
        p1.y = 1.0
        p1.z = 1.0

        self.point_list.append(copy(p0)) 
        self.point_list.append(copy(p1)) # You can append more pairs of points
        self.line.points = self.point_list

        self.pub_lines.publish(self.line) # It will draw a line between each pair of points

    def line_marker_init(self, line):
        line.header.frame_id="/odom"
        line.header.stamp=self.get_clock().now().to_msg()

        line.ns = "markers"
        line.id = 0

        line.type=Marker.LINE_LIST
        line.action = Marker.ADD
        line.pose.orientation.w = 1.0

        line.scale.x = 0.05
        line.scale.y= 0.05
        
        line.color.r = 1.0
        line.color.a = 1.0
        #line.lifetime = 0


def main(args=None):
    rclpy.init(args=args)

    cod3_node = CodingExercise3()
    
    rclpy.spin(cod3_node)

    cod3_node.destroy_node()
    rclpy.shutdown()


if __name__ == '__main__':
    main()

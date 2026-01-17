# Student name: Dominick Braico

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

# Further info:
# On markers: http://wiki.ros.org/rviz/DisplayTypes/Marker
# Laser Scan message: http://docs.ros.org/en/melodic/api/sensor_msgs/html/msg/LaserScan.html

# Split and merge algorithm adapted from following repository:
# https://github.com/Robotics-kosta/AMR-Line-extraction-from-Lidar-sensor-with-Split-and-Merge-algorithm/blob/master/src/main.py
def getDistance(P, Ps, Pe):
    """Point to line distance, where the line is given with points Ps (start) and Pe (end)"""

    #Check if line is defined by only one point (start and end are the same)
    if np.all(np.equal(Ps, Pe)):
        return np.linalg.norm(P - Ps) #return distance between point of interst and start/end point
    
    #Return distance between point (P) and the line defined by Ps and Pe
    return np.divide(np.abs(np.linalg.norm(np.cross(Pe - Ps, Ps - P))), np.linalg.norm(Pe - Ps))

#This is used to find the point in the point data that is farthest from the line established by end and start
#Segment will be split here
def GetMostDistant(P):
    dmax = 0 #Maximum distance
    index = -1
    #Loop through all other points and return point with largest distance from the line
    for i in range(1, len(P)):
        d = getDistance(P[i, :], P[0, :], P[-1, :]) #Find distance between current point and the line
        if d > dmax:
            index = i
            dmax = d
    return dmax, index

def SplitAndMerge(P, threshold):
    d, ind = GetMostDistant(P)

    #If the point with farthest distance is beyond the threshold, we split here and merge left and right side
    if d > threshold:
        P1 = SplitAndMerge(P[:ind+1, :], threshold)  # split and merge left array
        P2 = SplitAndMerge(P[ind:, :], threshold)    # split and merge right array
        points = np.vstack((P1[:-1, :], P2)) #Combines the left and right 
    else:
        points = np.vstack((P[0, :], P[-1, :])) #Combines points if farthest point is within tolerance
    return points

#Used to preprocess lidar data, as discussed in Siegwarts 4.7
def segment_points_by_spatial_gaps(points, gap_threshold):

    if len(points) < 2:
        return [points]

    segments = [] #List that will be filled with the segments, where each element is a segment containing points
    current_segment = [points[0]]

    for i in range(1, len(points)):

        # Spatial distance between consecutive points in lidar scan
        dist = np.linalg.norm(points[i] - points[i-1])


        if dist < gap_threshold:
            # Points are spatially close so include them in the same segment
            current_segment.append(points[i])
        else:
            # Large spatial gap so save current segment and start new one based on the next lidar scan
            if len(current_segment) >= 2:
                segments.append(np.array(current_segment))
            current_segment = [points[i]] #Start at new point for next segment

    # Add final segment
    if len(current_segment) >= 2:
        segments.append(np.array(current_segment))

    #Returns lidar scan segmented where each element is a collection of points belonging to a single segment, split and merge is done on each segment
    return segments

# Fits lidar data after segmentation using split and merge, returning the lines representing by the start and end ppoint
def line_fitting(points, split_threshold, max_line_length, gap_threshold):
   
    P = np.array(points)

    # preprocess into segments by spatial gaps
    segments = segment_points_by_spatial_gaps(P, gap_threshold)

    all_lines = []
    # apply split-and-merge to each segment independently 
    for segment in segments:
        
        #Skip the segment if there are not more than 2 points in it
        if len(segment) < 2:
            continue

        # Run split and merge on this segment
        result_points = SplitAndMerge(segment, split_threshold)

        # Convert segment results to lines and filter by length
        for i in range(len(result_points) - 1):
            p1 = result_points[i]
            p2 = result_points[i + 1]

            # Calculate line length
            line_length = np.linalg.norm(p2 - p1)

            # Only add lines shorter than max_line_length
            # I had to add this because lidar kept trying to generate the lines starting at robot center to the wall to it's right
            if line_length <= max_line_length:
                all_lines.append([(p1[0], p1[1]), (p2[0], p2[1])])

    return all_lines

class CodingExercise3(Node):

    def __init__(self):
        super().__init__('CodingExercise3')

        self.ranges = [] # lidar measurements
        self.angle_min = 0.0
        self.angle_max = 0.0
        self.angle_increment = 0.0

        # Robot pose in odom frame
        self.robot_x = 0.0
        self.robot_y = 0.0
        self.robot_theta = 0.0  # yaw angle

        self.point_list = [] # A list of points to draw lines
        self.line = Marker()
        self.line_marker_init(self.line)

        # Global map lines accumulates over time
        self.map_marker = Marker()
        self.map_marker_init(self.map_marker)
        self.global_lines = []  # Store all lines in global frame

        # Split and merge parameters
        self.split_threshold = 0.2  # tunable parameter. Lower means more segments 
        self.max_line_length = 6.0  # tunable paramters I need to prevent cross wall line fitting
        self.gap_threshold = 1.0  #paramters used in segmenting 
        self.max_range = 5.0  # Maximum valid lidar measuremnt
        self.min_range = 0.5  # Minimum valid lidar measuremetn 
        #Lidar data not within the min-max range will be filtered out

        # Ros subscribers and publishers
        self.subscription_ekf = self.create_subscription(Odometry, 'terrasentia/ekf', self.callback_ekf, 10)
        self.subscription_scan = self.create_subscription(LaserScan, 'terrasentia/scan', self.callback_scan, 10)
        self.pub_lines = self.create_publisher(Marker, 'lines', 10) #Used to publihs the lines to rviz2
        self.pub_map = self.create_publisher(Marker, 'line_map', 10)  #Used to publish map and visualize in rviz2


    #Gets robot orintation from rosbag
    def callback_ekf(self, msg):
        # Extract position
        self.robot_x = msg.pose.pose.position.x
        self.robot_y = msg.pose.pose.position.y

        # Extract orientation (quaternion to yaw)
        quat = msg.pose.pose.orientation

        # Convert quaternion to yaw angle (z-axis)
        # I dont care about other euler angles because robot representation is 2D
        self.robot_theta = np.arctan2(2.0 * (quat.w * quat.z + quat.x * quat.y), 1.0 - 2.0 * (quat.y * quat.y + quat.z * quat.z))


    #Lines procssed everytime new lidar data arrives
    def callback_scan(self, msg):
        self.ranges = list(msg.ranges) # Lidar measurements
        self.angle_min = msg.angle_min
        self.angle_max = msg.angle_max
        self.angle_increment = msg.angle_increment

        # print("some-ranges:", self.ranges[0:5])
        # print("Number of ranges:", len(self.ranges))

        # Process lines immediately when scan data arrives
        self.process_and_draw_lines()

    #Change lidar to cartesian coordinates
    def polar_to_cartesian(self, ranges):
        points = []

        for i, r in enumerate(ranges):
            # Skip invalid readings where scan is too fsr away or too close
            if r < self.min_range or r > self.max_range:
                continue

            # Calculate angle for current range reading (based on index of the lidar measurement)
            angle = self.angle_min + i * self.angle_increment

            # Convert to Cartesian
            x = r * np.cos(angle)
            y = r * np.sin(angle)
            points.append([x, y])

        return np.array(points) #Returns points in cartesian coordinates to be used in the split and merge function

    # Transform point from robot frame (base_link) to global frame (odom)
    def transform_to_global(self, local_x, local_y):
        # Rotation matrix
        cos_theta = np.cos(self.robot_theta)
        sin_theta = np.sin(self.robot_theta)

        # Apply rotation and translation
        #https://math.stackexchange.com/questions/3727911/new-x-y-position-after-rotating-around-z-axis

        #Just applying a translation matrix about z-axis 
        global_x = cos_theta * local_x - sin_theta * local_y + self.robot_x
        global_y = sin_theta * local_x + cos_theta * local_y + self.robot_y

        return global_x, global_y

    #Main function that procceses lidar data everytime new data is received and calls helpers to process data and draw lines in rviz2
    def process_and_draw_lines(self):

        #Do nothing if the lidar data is empty
        if len(self.ranges) == 0:
            return

        # Convert polar to cartesian
        cartesian_points = self.polar_to_cartesian(self.ranges)

        #If # points is only 1 or 0, do nothing
        if len(cartesian_points) < 2:
            return

        # Apply line fitting algorithm, produces lines in the local robot frame
        lines = line_fitting(cartesian_points, split_threshold=self.split_threshold,
                           max_line_length=self.max_line_length, gap_threshold=self.gap_threshold)

        #If there are no lines do not publish them for rviz2 visualization
        if len(lines) == 0:
            return

        # Clear previous lines
        self.point_list = []

        # Process each line
        for line in lines:
            p1_local, p2_local = line #Line representation as a start and end point (in robot/local frame)

            # Transform to global frame aka /odom
            p1_global_x, p1_global_y = self.transform_to_global(p1_local[0], p1_local[1])
            p2_global_x, p2_global_y = self.transform_to_global(p2_local[0], p2_local[1])

            # Add to global map
            self.global_lines.append([(p1_global_x, p1_global_y), (p2_global_x, p2_global_y)])

            # Visualize local lines in base_link frame
            p1 = Point()
            p1.x = float(p1_local[0])
            p1.y = float(p1_local[1])
            p1.z = 0.0

            p2 = Point()
            p2.x = float(p2_local[0])
            p2.y = float(p2_local[1])
            p2.z = 0.0

            self.point_list.append(p1)
            self.point_list.append(p2)

        # Publish local lines in base_link/robot frame 
        self.line.header.stamp = self.get_clock().now().to_msg()
        self.line.points = self.point_list
        self.pub_lines.publish(self.line)

        # Update and publish global map in odom frame
        self.update_global_map()
    
    # This function publishes the lines in the odometry frame for visuzalization in rviz
    # this is based on the provided functions
    def update_global_map(self):
        map_points = []

        for line in self.global_lines:
            p1_coords, p2_coords = line

            p1 = Point()
            p1.x = float(p1_coords[0])
            p1.y = float(p1_coords[1])
            p1.z = 0.0

            p2 = Point()
            p2.x = float(p2_coords[0])
            p2.y = float(p2_coords[1])
            p2.z = 0.0

            map_points.append(p1)
            map_points.append(p2)

        self.map_marker.points = map_points
        self.pub_map.publish(self.map_marker)


    def line_marker_init(self, line):
        # Use base_link for robot frame, I switched this from the template, so that the lines are in base link but the map is in odom
        line.header.frame_id = "base_link"  
        line.header.stamp = self.get_clock().now().to_msg()

        line.ns = "lidar_lines"
        line.id = 0

        line.type = Marker.LINE_LIST
        line.action = Marker.ADD
        line.pose.orientation.w = 1.0

        line.scale.x = 0.05 
        line.scale.y = 0.05

        line.color.r = 1.0  # Red lines
        line.color.g = 0.0
        line.color.b = 0.0
        line.color.a = 1.0

    def map_marker_init(self, marker):
        marker.header.frame_id = "odom"  # Use odom for global frame
        marker.header.stamp = self.get_clock().now().to_msg()

        marker.ns = "global_map"
        marker.id = 1

        marker.type = Marker.LINE_LIST
        marker.action = Marker.ADD
        marker.pose.orientation.w = 1.0

        marker.scale.x = 0.08  
        marker.scale.y = 0.08

        marker.color.r = 0.0 
        marker.color.g = 0.5
        marker.color.b = 1.0
        marker.color.a = 0.8


def main(args=None):
    rclpy.init(args=args)

    cod3_node = CodingExercise3()
    
    rclpy.spin(cod3_node)

    cod3_node.destroy_node()
    rclpy.shutdown()

if __name__ == '__main__':
    main()
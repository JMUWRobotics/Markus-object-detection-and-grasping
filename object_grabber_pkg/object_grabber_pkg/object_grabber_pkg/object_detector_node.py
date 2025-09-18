import time

import cv2
import numpy as np
from object_grabber_interfaces.action import Scan
from sklearn.cluster import DBSCAN
from ultralytics import YOLO

from object_grabber_pkg import control_msgs as mv
import rclpy
from cv_bridge import CvBridge
from geometry_msgs.msg import PointStamped
from rclpy.action import ActionServer
from rclpy.node import Node
from rclpy.time import Time
from sensor_msgs.msg import Image, CameraInfo, PointCloud2, JointState
from sensor_msgs_py import point_cloud2
from std_msgs.msg import Header, Float64MultiArray
from std_srvs.srv import Trigger
from tf2_ros import TransformListener, Buffer
from tf2_geometry_msgs import do_transform_point
import threading
from rclpy.callback_groups import ReentrantCallbackGroup
from message_filters import Subscriber, ApproximateTimeSynchronizer
from rclpy.qos import QoSProfile
import builtin_interfaces


class ObjectDetector(Node):
	def __init__(self):
		super().__init__('object_position_estimator')

		# Callback groups for parallel execution
		self.cb_group_default = ReentrantCallbackGroup()
		self.cb_group_frame = ReentrantCallbackGroup()
		self.cb_group_action = ReentrantCallbackGroup()
		self.cb_group_visualization = ReentrantCallbackGroup()

		# Create action server for scan requests
		self._action_server = ActionServer(
			self,
			Scan,
			'object_grabber/scan',
			self.execute_callback,
			callback_group=self.cb_group_action
		)

		# Declare parameters
		self.declare_parameter('camera', 'd435') # Defines the camera type, can be gripper_camera 'd405' or head camera 'd435'
		self.declare_parameter('visualize', True) # Visualize the results and publish annotated images on '/object_detection/image_annotated'
		self.declare_parameter('scale_percentage', 40) # Scale percentage for visualization
		self.declare_parameter('manual_control', False) # Flag for manual control of the camera during scanning

		self.camera = self.get_parameter('camera').get_parameter_value().string_value

		# Set up TF buffer and listener for coordinate transforms
		self.tf_buffer = Buffer(cache_time=rclpy.duration.Duration(seconds=120))
		self.tf_listener = TransformListener(self.tf_buffer, self)
	
		self.visualize = self.get_parameter('visualize').get_parameter_value().bool_value
		self.depth_scale = 0.001

		self.bridge = CvBridge()

		# Warm up the YOLO model to avoid delay on first prediction
		self.model = YOLO("yolo11n-seg.pt")
		dummy = np.zeros((640, 480, 3), dtype=np.uint8)
		self.model.predict(dummy)

		# Set camera topics and frame names based on camera type
		if self.camera == 'd405':
			self.image_frame = 'gripper_camera_color_optical_frame'
			self.topic_name_rgb = '/gripper_camera/color/image_rect_raw'
			self.topic_name_depth = '/gripper_camera/aligned_depth_to_color/image_raw'
			self.topic_name_info = '/gripper_camera/color/camera_info'
		elif self.camera == 'd435':
			self.image_frame = 'camera_color_optical_frame'
			self.topic_name_rgb = '/camera/color/image_raw'
			self.topic_name_depth = '/camera/aligned_depth_to_color/image_raw'
			self.topic_name_info = '/camera/color/camera_info'

		# Frame in which the points will be published
		self.world_frame = 'map'

		# Create subscriptions for image and camera info topics
		self.subscription_rgb = Subscriber(self, Image, self.topic_name_rgb, qos_profile=QoSProfile(depth=5))
		self.subscription_depth = Subscriber(self, Image, self.topic_name_depth, qos_profile=QoSProfile(depth=5))
		self.subscription_info = self.create_subscription(CameraInfo, self.topic_name_info, self.info_callback, 1, callback_group=self.cb_group_frame)

		self.sync = ApproximateTimeSynchronizer(
			[self.subscription_rgb, self.subscription_depth],
			queue_size=30,     # large enough buffer
			slop=0.01           # allow 50ms difference
		)
		self.sync.registerCallback(self.SyncCallback)

		# Create subscriptions and clients for joint states and limits
		self.joint_states_sub = self.create_subscription(JointState, '/joint_states', self.joint_state_callback, 1, callback_group=self.cb_group_default)
		self.joint_limits_cli = self.create_client(Trigger, '/get_joint_states', callback_group=self.cb_group_default)
		self.joint_limits_sub = self.create_subscription(JointState, '/joint_limits', self.joint_limits_callback, 1, callback_group=self.cb_group_default)

		# Create service clients for robot control
		self.activate_streaming_position_service = self.create_client(
			Trigger, '/activate_streaming_position', callback_group=self.cb_group_default)
		self.deactivate_streaming_position_service = self.create_client(
			Trigger, '/deactivate_streaming_position', callback_group=self.cb_group_default)
		self.switch_to_position_mode_service = self.create_client(
			Trigger, '/switch_to_position_mode', callback_group=self.cb_group_default)
		self.switch_to_navigation_mode_service = self.create_client(
			Trigger, '/switch_to_navigation_mode', callback_group=self.cb_group_default)

		# Create publishers for annotated images and point clouds
		self.image_pub = self.create_publisher(Image, '/object_detection/image_annotated', 1, callback_group=self.cb_group_default)
		self.object_cloud_pub = self.create_publisher(PointCloud2, '/object_detection/object_cloud', 1, callback_group=self.cb_group_default)
		self.object_cloud_pub_clustered = self.create_publisher(PointCloud2, '/object_detection/object_cloud_clustered', 1, callback_group=self.cb_group_default)
		self.pub_cmd_pose = self.create_publisher(Float64MultiArray, '/joint_pose_cmd', 1, callback_group=self.cb_group_default)
	
		# Initialize state variables
		self.limits_received = False
		self.joint_status = None
		self.joint_limits = None
		self.camera_info = None
		self.last_depth = None
		self.last_rgb = None
		self.last_stamp = None
		self.fx = self.fy = self.cx = self.cy = None

		self.points = []
		self.i = 0

		self.visualize_data = None
		self.visualize_data_changed = False
		timer_period = 0.2  # seconds
		self.timer = self.create_timer(timer_period, self.visualize_callback, callback_group=self.cb_group_visualization)

		# Lock for synchronizing frame access
		self.frame_lock = threading.Lock()

		self.get_logger().info("Object Detector Node has been started")


	def SyncCallback(self, rgb_frame, depth_frame):
		with self.frame_lock:
			self.rgb_callback(rgb_frame)
			self.depth_callback(depth_msg=depth_frame)
			time_diff = (rgb_frame.header.stamp.sec + rgb_frame.header.stamp.nanosec*1e-9) - (depth_frame.header.stamp.sec + depth_frame.header.stamp.nanosec*1e-9)
			if abs(time_diff) != 0.0:
				self.get_logger().warn("Time difference between RGB and Depth frame is too high: " + str(time_diff))

	# Camera info callback: stores camera parameters
	def info_callback(self, info_msg: CameraInfo):
		self.get_logger().debug("Received new camera_info")
		if self.camera_info is None:
			self.camera_info = info_msg
			self.fx = info_msg.k[0]
			self.fy = info_msg.k[4]
			self.cx = info_msg.k[2]
			self.cy = info_msg.k[5]

	# Depth image callback: stores latest depth image
	def depth_callback(self, depth_msg: Image):
		self.get_logger().debug("Received new depth image")
		if self.camera == 'd405':
			self.last_depth = self.bridge.imgmsg_to_cv2(depth_msg, desired_encoding='passthrough')
		elif self.camera == 'd435':
			# Rotate the depth image to have the correct orientation
			new_last_depth = self.bridge.imgmsg_to_cv2(depth_msg, desired_encoding='passthrough')
			self.last_depth = cv2.rotate(new_last_depth, cv2.ROTATE_90_CLOCKWISE)
	
	# RGB image callback: stores latest RGB image
	def rgb_callback(self, rgb_msg: Image):
		self.get_logger().debug("Received new RGB image")
		self.last_stamp = rgb_msg.header.stamp
		if self.camera == 'd405':
			self.last_rgb = self.bridge.imgmsg_to_cv2(rgb_msg, desired_encoding='bgr8')
		elif self.camera == 'd435':
			new_last_rgb = self.bridge.imgmsg_to_cv2(rgb_msg, desired_encoding='bgr8')
			# Rotate the image to have the correct orientation
			self.last_rgb = cv2.rotate(new_last_rgb, cv2.ROTATE_90_CLOCKWISE)

	# Joint state callback: stores latest joint states
	def joint_state_callback(self, msg: JointState):
		status = {}
		for name, position in zip(msg.name, msg.position):
			status[name] = position
		self.joint_status = status

	# Joint limits callback: stores joint limits
	def joint_limits_callback(self, msg: JointState):
		status = {}
		for name, lower_limit, upper_limit in zip(msg.name, msg.position, msg.velocity):
			status[name] = lower_limit, upper_limit
		self.joint_limits = status
		self.limits_received = True

	# Joint limits service call: Triggers the service for publishing joint limits and waits for joint limits to be received
	def call_joint_limits(self):
		self.limits_received = False
		self.joint_limits = None

		req = Trigger.Request()
		future = self.joint_limits_cli.call_async(req)
		while rclpy.ok() and not future.done():
			time.sleep(0.05)
			self.get_logger().info("Waiting for joint limits...")	

		if self.joint_limits:
			self.get_logger().info(f'Received: {self.joint_limits}')
		else:
			self.get_logger().warn('No message received in time.')

	# Action server callback: Executes the scan action
	def execute_callback(self, goal_handle):
		self.get_logger().info("Start Scan")
		n_steps = 120 # Number of steps for scanning
		n_pic = 3 # Number of pictures to take at each step
		detected_points = [] 

		manual_control = self.get_parameter('manual_control').get_parameter_value().bool_value
		
		if manual_control:
			for i in range(n_steps):
				if not goal_handle.is_cancel_requested:
					self.get_logger().info("Goal cancelled")
					goal_handle.canceled()
					return Scan.Result(success=False, cloud=None)
				detected_points.extend(self.detect_objects())
				time.sleep(0.3)
		else:
			# Activate streaming position mode for commanding the robot over a topic
			activate_req = Trigger.Request()
			activate_future = self.activate_streaming_position_service.call_async(activate_req)
			while rclpy.ok() and not activate_future.done():
				time.sleep(0.5)
			# Switch to navigation mode for allowing position commands
			switch_req = Trigger.Request()
			switch_future = self.switch_to_position_mode_service.call_async(switch_req)
			while rclpy.ok() and not switch_future.done():
				time.sleep(0.01)

			# Get the current joint limits and generate scan positions
			self.call_joint_limits()
			steps = mv.generate_scan_positions(head_tilt=-0.5, steps=n_steps, joint_status=self.joint_status,
											joint_limits=self.joint_limits,
											)

			# Publish the scan positions and estimate object positions
			for step in steps:
				if goal_handle.is_cancel_requested:
					self.get_logger().info("Goal cancelled")
					goal_handle.canceled()
					return Scan.Result(success=False, cloud=None)
				self.pub_cmd_pose.publish(step)
				time.sleep(0.05)
				for pic in range(n_pic):
					detected_points.extend(self.detect_objects())
					time.sleep(0.00)

			# Switch to navigation mode for allowing navigation
			switch_req = Trigger.Request()
			switch_future = self.switch_to_navigation_mode_service.call_async(switch_req)
			while rclpy.ok() and not switch_future.done():
				time.sleep(0.01)

			# Deactivate streaming position mode
			deactivate_req = Trigger.Request()
			deactivate_future = self.deactivate_streaming_position_service.call_async(deactivate_req)
			while not deactivate_future.done() and rclpy.ok():
				time.sleep(0.01)

		self.get_logger().info(f"Scan finished. Detected {len(detected_points)} points.")

		if not detected_points:
			self.get_logger().warn("No objects detected during scan.")
			goal_handle.abort()
			return Scan.Result(success=False, cloud=None)

		# Convert detected points to PointCloud2 format and publish them for visualization
		detected_points = self.transform_points(detected_points)
		_ = self.points_to_p2c(detected_points)
		# Cluster the detected points to find object centroids
		object_pc = self.cluster_points(detected_points)

		# Prepare and return action result
		result = Scan.Result()
		if object_pc is not None:
			result.success = True
			result.cloud = object_pc
			goal_handle.succeed()
		else:
			result.success = False
			goal_handle.abort()
		return result

	# Detects objects in the current RGB and depth frames using YOLO and triangulation
	def detect_objects(self) -> list[PointStamped]:

		with self.frame_lock:
			# Check if all required data is available
			if self.camera_info is None: self.get_logger().warn('There is no camera info')
			if self.last_depth is None: self.get_logger().warn('There is no depth image')
			if self.last_rgb is None: self.get_logger().warn('There is no rgb image')
			if self.camera_info is None or self.last_depth is None or self.last_rgb is None: return []

			rgb_image = self.last_rgb.copy()
			depth_image = self.last_depth.copy()
			stamp = builtin_interfaces.msg.Time()
			stamp.sec = self.last_stamp.sec
			stamp.nanosec = self.last_stamp.nanosec

		# Initialize accepted objects and confidence threshold
		accepted_objects = {'bottle', 'cup'}
		confidences = 0.4

		# Run YOLO model on the last RGB image
		yolo_results = self.model.predict(rgb_image)
		result_boxes = yolo_results[0].boxes.cpu().numpy()

		names = yolo_results[0].names
		valid_objects = []
		if len(result_boxes) == 0:
			self.get_logger().warn("No objects detected by YOLO.")
		elif yolo_results[0].masks is None:
			self.get_logger().error("No segmentation masks available")
		else:
			# Iterate over detected boxes and filter by class and confidence
			for i, box_i in enumerate(result_boxes):
				class_id = int(box_i.cls.item())
				class_name = names[class_id]
				confidence_i = box_i.conf.item()

				if class_name not in accepted_objects or confidence_i < confidences: continue
				# Resize mask to match depth image
				mask = cv2.resize(yolo_results[0].masks.data[i].cpu().numpy(), depth_image.shape[:2][::-1],
								interpolation=cv2.INTER_NEAREST,
								)
				valid_objects.append((i, class_name, box_i, mask))

		res_points = []

		if not valid_objects:
			self.get_logger().warn("No objects detected")
		else:
			self.get_logger().info(f"Detected objects: {len(valid_objects)}")

			for i, (index, class_name, box, mask) in enumerate(valid_objects):
				box_min_x, box_min_y, box_max_x, box_max_y = box.xyxy[0]

				depth_crop = depth_image.copy()
				mask_crop = mask.copy()

				# # Crop depth image to bounding box
				# depth_crop = depth_image[int(box_min_y):int(box_max_y), int(box_min_x):int(box_max_x)]

				# # Crop mask to same bounding box dimensions
				# mask_crop = mask[int(box_min_y):int(box_max_y), int(box_min_x):int(box_max_x)]

				# Apply mask to get depth values of detected object
				depth_values = depth_crop[mask_crop == 1]  # Use threshold for segmentation mask
				depth_values = depth_values[depth_values != 0] # Remove erroneous depth values

				if depth_values.size == 0:
					self.get_logger().warn("No depth values detected in mask. Skipping object detection.")
					continue

				# Estimate depth as the median of the masked depth values
				estimated_depth = np.nanpercentile(depth_values, 50) * self.depth_scale

				if estimated_depth is None or estimated_depth == 0.0:
					continue

				box_center_x = (box_min_x + box_max_x) / 2
				box_center_y = (box_min_y + box_max_y) / 2

				if self.camera == 'd435':
					# Adjust coordinates for D435 camera orientation
					box_center_y2 = box_center_y
					box_center_y = (self.camera_info.height - 1) - box_center_x
					box_center_x = box_center_y2

				# Calculate 3D coordinates in camera frame
				# Using pinhole camera model: x = (u - cx) * depth / fx, y = (v - cy) * depth / fy
				# where (u, v) are pixel coordinates, (cx, cy) are the camera center coordinates,
				# and (fx, fy) are the focal lengths in pixels
				center_coord_x = (box_center_x - self.cx) * estimated_depth/ self.fx
				center_coord_y = (box_center_y - self.cy) * estimated_depth/ self.fy

				self.get_logger().error(f"Detected object {i}: {center_coord_x}, {center_coord_y}, {estimated_depth}")

				# Create PointStamped message for the detected object
				point_msg = PointStamped()
				point_msg.header.stamp = stamp
				point_msg.header.frame_id = self.image_frame
				point_msg.point.x = center_coord_x
				point_msg.point.y = center_coord_y
				point_msg.point.z = estimated_depth

				res_points.append(point_msg)
				
		self.visualize_data = (rgb_image, valid_objects)
		self.visualize_data_changed = True
		return res_points
		# Visualize rgb_image with bounding boxes and centers if enabled on /object_detection/image_annotated topic

	def visualize_callback(self):
		visualize = self.get_parameter('visualize').get_parameter_value().bool_value
		if visualize and self.visualize_data_changed:
			self.visualize_data_changed = False
			rgb_image, valid_objects = self.visualize_data
			last_rgb_visualization = rgb_image.copy()
			if valid_objects: 
				# Draw bounding boxes and centers
				for i, (index, class_name, box, mask) in enumerate(valid_objects):
					box_min_x, box_min_y, box_max_x, box_max_y = box.xyxy[0]
					box_center_x = (box_min_x + box_max_x) / 2
					box_center_y = (box_min_y + box_max_y) / 2
					cv2.rectangle(last_rgb_visualization,
								(int(box_min_x), int(box_min_y)),
								(int(box_max_x), int(box_max_y)),
								(0, 255, 0), 2,
								)
					cv2.circle(last_rgb_visualization,
							(int(box_center_x), int(box_center_y)),
							5, (0, 0, 255), -1,
							)

					# Draw mask contours
					contours, _ = cv2.findContours(
						mask.astype(np.uint8),
						cv2.RETR_EXTERNAL,
						cv2.CHAIN_APPROX_SIMPLE,
					)
					cv2.drawContours(last_rgb_visualization, contours, -1, (0, 255, 0), 2)

			# Downscale the image for visualization
			scale_percent = self.get_parameter('scale_percentage').get_parameter_value().integer_value

			width = int(last_rgb_visualization.shape[1] * scale_percent / 100)
			height = int(last_rgb_visualization.shape[0] * scale_percent / 100)
			dim = (width, height)
			last_rgb_visualization = cv2.resize(last_rgb_visualization, dim, interpolation=cv2.INTER_AREA)

			# Convert the image to ROS message format and publish
			image_msg = self.bridge.cv2_to_imgmsg(last_rgb_visualization, encoding='bgr8')
			image_msg.header.stamp = self.get_clock().now().to_msg()
			image_msg.header.frame_id = self.image_frame

			self.image_pub.publish(image_msg)

			self.last_visualize_data = self.visualize_data

	def transform_points(self, points: list[PointStamped]) -> list[PointStamped]:
		# Transform point from camera frame to world frame
		res_points = []
		for point_msg in points:
			try:
				transform = self.tf_buffer.lookup_transform(
				target_frame=self.world_frame,
				source_frame=self.image_frame,
				time= Time.from_msg(point_msg.header.stamp),
				)
				point_transformed = do_transform_point(point_msg, transform)
				res_points.append(point_transformed)

			except Exception as e:
				self.get_logger().error(f"Transform failed: {e}")
				continue
		return res_points
	
	# Returns and Publishes a PointCloud2 message from a list of PointStamped
	def points_to_p2c(self, points: list[PointStamped]) -> PointCloud2:
		points_xyz = [(p.point.x, p.point.y, p.point.z) for p in points]
		header = Header()
		header.frame_id = self.world_frame
		# Create PointCloud2 message from the points
		header.stamp = self.get_clock().now().to_msg()
		pc2_msg = point_cloud2.create_cloud_xyz32(header, points_xyz)
		# Publish the PointCloud2 message
		self.object_cloud_pub.publish(pc2_msg)
		return pc2_msg

	# Clusters detected points using DBSCAN and publishes centroids as a point cloud
	def cluster_points(self, points: list[PointStamped]) -> PointCloud2:
		self.get_logger().info('Start Clustering')

		points_xyz = [(p.point.x, p.point.y, p.point.z) for p in points]
		X = np.array(points_xyz)

		# Perform DBSCAN clustering with an epsilon of 0.05 meters and minimum samples of 10
		dbscan = DBSCAN(eps=0.5, min_samples=10)
		labels = dbscan.fit_predict(X)

		unique_labels = set(labels)
		unique_labels.discard(-1)  

		if not unique_labels:
			self.get_logger().warn("No clusters found in the point cloud.")
			return None

		centroids = {}

		# Calculate centroids for each cluster
		for label in unique_labels:
			cluster_points = X[labels == label]
			centroid = cluster_points.mean(axis=0)
			centroids[label] = centroid
		centroids_points = [(centroid[0], centroid[1], centroid[2]) for centroid in centroids.values()]

		self.get_logger().error('####################################################')
		self.get_logger().error('Centroids')
		self.get_logger().error(str(centroids))
		self.get_logger().error('####################################################')

		# Create PointCloud2 message from the centroids
		header = Header()
		header.frame_id = self.world_frame
		pc2_msg = point_cloud2.create_cloud_xyz32(header, centroids_points)
		self.object_cloud_pub_clustered.publish(pc2_msg)
		return pc2_msg


def main(args=None):
	rclpy.init(args=args)
	node = ObjectDetector()
	executor = rclpy.executors.MultiThreadedExecutor()
	executor.add_node(node)
	executor.spin()
	node.destroy_node()
	rclpy.shutdown()


if __name__ == "__main__":
	main()

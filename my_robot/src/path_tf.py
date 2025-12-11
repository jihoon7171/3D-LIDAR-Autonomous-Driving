#!/usr/bin/env python3
import math
import numpy as np
import rospy
from geometry_msgs.msg import Twist, PoseStamped, Point
from nav_msgs.msg import Odometry, Path
from jsk_recognition_msgs.msg import BoundingBoxArray
from std_msgs.msg import Bool
from visualization_msgs.msg import Marker, MarkerArray
from tf.transformations import euler_from_quaternion
from math import sqrt, atan2
from scipy.interpolate import PchipInterpolator
import tf2_ros
from tf2_geometry_msgs import PointStamped

class PIDController:
    def __init__(self, kp, ki, kd):
        self.kp = kp
        self.ki = ki
        self.kd = kd
        self.prev_error = 0.0
        self.integral = 0.0
        self.integral_limit = 0.5
        self.reset_integral = False

    def angle_diff(self, a, b):
        if not (-math.pi <= a <= math.pi and -math.pi <= b <= math.pi):
            rospy.logwarn(f"비정상 각도 입력: a={a:.4f}, b={b:.4f}")
            return 0.0
        diff = a - b
        while diff > math.pi:
            diff -= 2 * math.pi
        while diff < -math.pi:
            diff += 2 * math.pi
        return diff

    def compute(self, setpoint, measured_value, dt):
        error = self.angle_diff(setpoint, measured_value)
        if dt < 0.01:
            dt = 0.01
        if self.reset_integral:
            self.integral = 0.0
            self.reset_integral = False
        self.integral += error * dt
        self.integral = max(min(self.integral, self.integral_limit), -self.integral_limit)
        derivative = (error - self.prev_error) / dt
        output = self.kp * error + self.ki * self.integral + self.kd * derivative
        self.prev_error = error
        max_angular_vel = 0.04
        return max(min(output, max_angular_vel), -max_angular_vel)


class RobotController:
    def __init__(self):
        self.twist = Twist()
        self.target_path = []
        self.local_path = []
        self.target_index = 0
        self.local_target_index = 0
        self.drive_count = 0
        self.state = "FOLLOW_PATH"
        self.now_obstacle = False
        self.pid_controller = PIDController(1.2, 0.005, 0.05)
        self.previous_time = None
        self.initialized = False
        self.obstacles = []
        self.send_bool_flag = False
        self.current_vel = [0.0, 0.0]
        self.closest_obst = None
        self.last_replan_time = rospy.Time.now()
        self.now_obst_dist = float('inf')
        self.tf_buffer = tf2_ros.Buffer()
        self.tf_listener = tf2_ros.TransformListener(self.tf_buffer)

        # 파라미터 설정
        self.distance_threshold = 0.4
        self.linear_speed = 0.01
        self.safe_d = 1.2
        self.k_int = 1.5
        self.k_obst = 4.0
        self.k_road = 2.5
        self.k_boundary = 2.5
        self.lane_width = 2.0
        self.length = 1.0
        self.min_path_distance = 0.1
        self.influence_range = 1.3
        # 퍼블리셔 및 구독자
        self.robot_marker_pub = rospy.Publisher('/robot_position_marker3', Marker, queue_size=1)
        self.pub = rospy.Publisher('/cmd_vel', Twist, queue_size=10)
        self.bool_signal_pub = rospy.Publisher('/bool_signal', Bool, queue_size=10)
        self.path_pub = rospy.Publisher('/local_path_9', Path, queue_size=10)
        self.global_path_pub = rospy.Publisher('/global_path_4', Path, queue_size=10)
        self.obstacle_marker_pub = rospy.Publisher('/obstacle_markers5', MarkerArray, queue_size=10)
        rospy.Subscriber('/rosbag_odometry', Odometry, self.save_path)
        rospy.Subscriber('/localization', Odometry, self.move, queue_size=1)
        rospy.Subscriber('/obstacle_detector/jsk_bboxes', BoundingBoxArray, self.detect_all_obstacle)
        rospy.loginfo("RobotController 초기화 완료")
        
    def publish_robot_position_marker(self, x, y):
        marker = Marker()
        marker.header.frame_id = "map"  # camera_init -> map
        marker.header.stamp = rospy.Time.now()
        marker.ns = "robot"
        marker.id = 0
        marker.type = Marker.SPHERE
        marker.action = Marker.ADD
        marker.pose.position.x = x
        marker.pose.position.y = y
        marker.pose.position.z = 0.0
        marker.pose.orientation.w = 1.0
        marker.scale.x = 0.25
        marker.scale.y = 0.25
        marker.scale.z = 0.25
        marker.color.r = 0.0
        marker.color.g = 1.0
        marker.color.b = 0.0
        marker.color.a = 1.0
        marker.lifetime = rospy.Duration(0)
        self.robot_marker_pub.publish(marker)

    def cal_distance(self, x, y, gox, goy):
        return sqrt((x - gox) ** 2 + (y - goy) ** 2)

    def int_force(self, current_x, current_y, index):
        int_x, int_y = 0, 0
        if index == 0:
            x1, y1 = current_x, current_y
            x2, y2 = self.target_path[index][0:2]
            d = self.cal_distance(x1, y1, x2, y2) + 1e-6
            force_mag = -self.k_int * (d - self.length)
            int_x = force_mag * (x2 - x1) / d
            int_y = force_mag * (y2 - y1) / d
        elif index >= len(self.target_path) - 1:
            x1, y1 = current_x, current_y
            x2, y2 = self.target_path[index - 1][0:2]
            d = self.cal_distance(x1, y1, x2, y2) + 1e-6
            force_mag = -self.k_int * (d - self.length)
            int_x = force_mag * (x1 - x2) / d
            int_y = force_mag * (y1 - y2) / d
        else:
            x1, y1 = current_x, current_y
            x2, y2 = self.target_path[index - 1][0:2]
            x3, y3 = self.target_path[index][0:2]
            one_d = self.cal_distance(x1, y1, x2, y2) + 1e-6
            two_d = self.cal_distance(x1, y1, x3, y3) + 1e-6
            one_force_mag = -self.k_int * (one_d - self.length)
            one_x = one_force_mag * (x1 - x2) / one_d
            one_y = one_force_mag * (y1 - y2) / one_d
            two_force_mag = -self.k_int * (two_d - self.length)
            two_x = two_force_mag * (x3 - x1) / two_d
            two_y = two_force_mag * (y3 - y1) / two_d
            int_x, int_y = one_x + two_x, one_y + two_y
        return int_x, int_y


    # def obs_force(self, x1, y1):
    #     # 장애물이 없으면 척력 0 반환
    #     if not self.obstacles:
    #         return 0.0, 0.0

    #     # 가장 가까운 장애물 선택 (self.obstacles는 이미 거리순으로 정렬됨)
    #     _, (x2, y2) = self.obstacles[0]  # 첫 번째 요소가 가장 가까운 장애물

    #     # 거리 계산
    #     d = self.cal_distance(x1, y1, x2, y2) + 1e-6
    #     if d <= self.safe_d:
    #         d = self.safe_d + 0.01

    #     # 척력 크기 계산
    #     force_mag = self.k_O / (d - self.safe_d)

    #     # 척력 방향 계산
    #     obst_x = (x1 - x2) / d
    #     obst_y = (y1 - y2) / d

    #     # 척력 크기 적용
    #     obst_x = obst_x * force_mag
    #     obst_y = obst_y * force_mag

    #     # 디버깅 로그 추가 (선택 사항)
    #     rospy.loginfo(f"가장 가까운 장애물: ({x2:.2f}, {y2:.2f}), 거리: {d:.2f}, 척력: ({obst_x:.2f}, {obst_y:.2f})")

    #     return obst_x, obst_y
    
    def road_force(self, x,y, k_road_left=0.5, k_road_right=0.5, b=1.0):
        road_width = self.lane_width
        node_pos = np.array([x, y])

        half_width = road_width / 2.0
        road_left_pos = np.array([node_pos[0], node_pos[1] - half_width])
        road_right_pos = np.array([node_pos[0], node_pos[1] + half_width])
 
        dist_left = np.linalg.norm(node_pos - road_left_pos)
        dist_right = np.linalg.norm(node_pos - road_right_pos)

  
        epsilon = 1e-10
        dist_left = max(dist_left, epsilon)
        dist_right = max(dist_right, epsilon)

   
        unit_vector_left = (node_pos - road_left_pos) / dist_left
        unit_vector_right = (node_pos - road_right_pos) / dist_right


        F_road_left = (k_road_left * b / dist_left) * unit_vector_left
        F_road_right = (k_road_right * b / dist_right) * unit_vector_right

      
        F_road = F_road_left + F_road_right

        return F_road


    def generate_local_path(self, current_x, current_y, target_x, target_y, obst_x, obst_y):

        num_points = 4
        local_path = [[current_x, current_y]]

        total_dist = self.cal_distance(current_x, current_y, target_x, target_y)
        base_step_dist = total_dist / (num_points - 1) if total_dist > 0 else 0.01

        k_attraction = self.k_int
        k_repulsion = self.k_obst * 5
        influence_range = self.influence_range

        rospy.loginfo(f"APF 기반 로컬 경로 생성 시작: 현재=({current_x:.2f}, {current_y:.2f}), "
                    f"목표=({target_x:.2f}, {target_y:.2f}), 장애물=({obst_x if obst_x else '없음'}, {obst_y if obst_y else '없음'})")

        repel_direction = 0  # -1: 오른쪽, +1: 왼쪽

        if obst_x is not None and obst_y is not None:
            dist_to_obst = self.cal_distance(current_x, current_y, obst_x, obst_y)
            if dist_to_obst > 0.1:
                repel_mag = k_repulsion / dist_to_obst
                angle_to_obst = math.atan2(current_y - obst_y, current_x - obst_x)

                # 목표 방향
                dist_to_target = self.cal_distance(current_x, current_y, target_x, target_y)
                attract_x = k_attraction * (target_x - current_x) / dist_to_target
                attract_y = k_attraction * (target_y - current_y) / dist_to_target

                # 좌/우 회피 벡터
                repel_left = (
                    repel_mag * math.cos(angle_to_obst + math.pi / 2),
                    repel_mag * math.sin(angle_to_obst + math.pi / 2)
                )
                repel_right = (
                    repel_mag * math.cos(angle_to_obst - math.pi / 2),
                    repel_mag * math.sin(angle_to_obst - math.pi / 2)
                )

                # attract 방향성과의 dot product 비교
                dot_left = repel_left[0] * attract_x + repel_left[1] * attract_y
                dot_right = repel_right[0] * attract_x + repel_right[1] * attract_y

                repel_direction = 1 if dot_left > dot_right else -1  # 1: 왼쪽, -1: 오른쪽

        x, y = current_x, current_y
        for i in range(num_points - 1):
            dist_to_target = self.cal_distance(x, y, target_x, target_y)
            if dist_to_target < 1e-6:
                break

            attract_x = k_attraction * (target_x - x) / dist_to_target
            attract_y = k_attraction * (target_y - y) / dist_to_target

            repel_x, repel_y = 0.0, 0.0
            if obst_x is not None and obst_y is not None:
                dist_to_obst = self.cal_distance(x, y, obst_x, obst_y)
                if 0.1 < dist_to_obst < influence_range:
                    repel_mag = k_repulsion / dist_to_obst
                    angle_to_obst = math.atan2(y - obst_y, x - obst_x)
                    repel_angle = angle_to_obst + repel_direction * math.pi / 2
                    repel_x = repel_mag * math.cos(repel_angle)
                    repel_y = repel_mag * math.sin(repel_angle)

            road_x, road_y = self.road_force(x, y)

            total_x = attract_x + repel_x + road_x
            total_y = attract_y + repel_y + road_y

            force_magnitude = math.sqrt(total_x ** 2 + total_y ** 2)
            if force_magnitude < 1e-6:
                break

            adjusted_step_dist = min(base_step_dist, force_magnitude * 0.3)
            step_x = (total_x / force_magnitude) * adjusted_step_dist
            step_y = (total_y / force_magnitude) * adjusted_step_dist

            x += step_x
            y += step_y

            y = max(min(y, self.lane_width - 0.3), -self.lane_width + 0.3)

            local_path.append([x, y])

            if self.cal_distance(x, y, target_x, target_y) < 0.1:
                break

        local_path.append([target_x, target_y])

        # 스무딩
        x_coords = [pt[0] for pt in local_path]
        y_coords = [pt[1] for pt in local_path]
        t = np.linspace(0, 1, len(local_path))
        t_new = np.linspace(0, 1, num_points)
        interpolator_x = PchipInterpolator(t, x_coords)
        interpolator_y = PchipInterpolator(t, y_coords)
        smooth_x = interpolator_x(t_new)
        smooth_y = interpolator_y(t_new)
        smooth_path = [(x, y, 0.0) for x, y in zip(smooth_x, smooth_y)]

        rospy.loginfo(f"로컬 경로 생성 완료: 포인트 수={len(smooth_path)}, "
                    f"처음=({smooth_path[0][0]:.2f}, {smooth_path[0][1]:.2f}), "
                    f"끝=({smooth_path[-1][0]:.2f}, {smooth_path[-1][1]:.2f})")

        return smooth_path


    def publish_local_path(self):
        if self.state == "AVOID_OBSTACLE" and self.local_path:
            path_msg = Path()
            path_msg.header.frame_id = "map"  # camera_init -> map
            path_msg.header.stamp = rospy.Time.now()
            for x, y, _ in self.local_path:
                pose = PoseStamped()
                pose.header = path_msg.header
                pose.pose.position.x = x
                pose.pose.position.y = y
                path_msg.poses.append(pose)
            self.path_pub.publish(path_msg)
            rospy.loginfo(f"로컬 경로 퍼블리시: {len(self.local_path)} 포인트")

    def publish_global_path(self):
        path_msg = Path()
        path_msg.header.frame_id = "map"  # camera_init -> map
        path_msg.header.stamp = rospy.Time.now()
        for x, y, _ in self.target_path:
            pose = PoseStamped()
            pose.header = path_msg.header
            pose.pose.position.x = x
            pose.pose.position.y = y
            path_msg.poses.append(pose)
        self.global_path_pub.publish(path_msg)
        rospy.loginfo(f"글로벌 경로 퍼블리시: {len(self.target_path)} 포인트")

    def publish_obstacles(self):
        marker_array = MarkerArray()
        for idx, (_, (x, y)) in enumerate(self.obstacles):
            marker = Marker()
            marker.header.frame_id = "map"  # camera_init -> map
            marker.header.stamp = rospy.Time.now()
            marker.ns = "obstacles"
            marker.id = idx
            marker.type = Marker.SPHERE
            marker.action = Marker.ADD
            marker.pose.position.x = x
            marker.pose.position.y = y
            marker.pose.position.z = 0.0
            marker.pose.orientation.w = 1.0
            marker.scale.x = 0.2
            marker.scale.y = 0.2
            marker.scale.z = 0.2
            marker.color.r = 1.0
            marker.color.g = 0.0
            marker.color.b = 0.0
            marker.color.a = 1.0
            marker.lifetime = rospy.Duration(0.1)
            marker_array.markers.append(marker)
        self.obstacle_marker_pub.publish(marker_array)
    #    rospy.loginfo(f"장애물 마커 퍼블리시: {len(marker_array.markers)}개")
    def publish_obstacles(self):
        marker_array = MarkerArray()
        if self.obstacles:
            # 가장 가까운 장애물만 처리
            _, (x, y) = self.obstacles[0]  # 정렬된 obstacles의 첫 번째 요소
            marker = Marker()
            marker.header.frame_id = "map"  # map 좌표계 사용
            marker.header.stamp = rospy.Time.now()
            marker.ns = "obstacles"
            marker.id = 0  # 단일 마커로 고정
            marker.type = Marker.SPHERE
            marker.action = Marker.ADD
            marker.pose.position.x = x
            marker.pose.position.y = y
            marker.pose.position.z = 0.0
            marker.pose.orientation.w = 1.0
            marker.scale.x = 0.2
            marker.scale.y = 0.2
            marker.scale.z = 0.2
            marker.color.r = 1.0  # 빨간색
            marker.color.g = 0.0
            marker.color.b = 0.0
            marker.color.a = 1.0
            marker.lifetime = rospy.Duration(0.1)  # 0.1초 지속
            marker_array.markers.append(marker)
        else:
            # 장애물이 없을 경우 빈 마커로 이전 마커 삭제
            marker = Marker()
            marker.header.frame_id = "map"
            marker.header.stamp = rospy.Time.now()
            marker.ns = "obstacles"
            marker.id = 0
            marker.action = Marker.DELETE
            marker_array.markers.append(marker)
        
        self.obstacle_marker_pub.publish(marker_array)
        rospy.loginfo(f"장애물 마커 퍼블리시: {len(marker_array.markers)}개")

    def find_closest_global_waypoint(self, current_x, current_y):
        min_dist = float('inf')
        closest_idx = self.target_index
        for i, (x, y, _) in enumerate(self.target_path[:]):
            dist = self.cal_distance(current_x, current_y, x, y)
            if dist < min_dist:
                min_dist = dist
                closest_idx = i
        return closest_idx
    
    def detect_all_obstacle(self, msg):
        self.obstacles = []
        current_x, current_y = self.get_current_position()
        for box in msg.boxes:
            try:
                # 바운딩 박스 좌표는 이미 map 프레임 기준
                x = box.pose.position.x
                y = box.pose.position.y
                # z는 필요에 따라 사용 (여기서는 0으로 고정)
                # rospy.loginfo(f"장애물 좌표 (map 프레임): ({x:.2f}, {y:.2f})")
                d = self.cal_distance(current_x, current_y, x, y)
                rospy.logdebug(f"장애물 감지 시도: 위치=({x:.2f}, {y:.2f}), 거리={d:.2f}, 내 위치: ({current_x}, {current_y})")
                if d <= self.influence_range * 2:
                    self.obstacles.append((d, (x, y)))
            except AttributeError as e:
                rospy.logwarn(f"장애물 데이터 오류: {e}")
                continue
        
        if self.obstacles:
            self.obstacles.sort()
            self.now_obstacle = True
            self.closest_obst = self.obstacles[0][1]
            self.now_obst_dist = self.obstacles[0][0]
            rospy.loginfo(f"장애물 감지: {len(self.obstacles)}개, 가장 가까운 장애물=({self.closest_obst[0]:.2f}, {self.closest_obst[1]:.2f}), "
                        f"거리={self.cal_distance(current_x, current_y, self.closest_obst[0], self.closest_obst[1]):.2f}, 내 위치: ({current_x}, {current_y})")
        else:
            self.now_obstacle = False
            self.closest_obst = None
            self.now_obst_dist = float('inf')
            rospy.loginfo("장애물 없음")
        self.publish_obstacles()

    # def detect_all_obstacle(self, msg):
    #     self.obstacles = []
    #     current_x, current_y = self.get_current_position()
    #     for box in msg.boxes:
    #         try:
    #             #livox_frame에서 map으로 좌표 변환
    #             point = PointStamped()
    #             point.header.frame_id = "livox_frame"
    #             point.header.stamp = rospy.Time.now()
    #             #rospy.loginfo(f"TF 변환 요청 타임스탬프: {point.header.stamp}")
    #             #point.header.stamp = msg.header.stamp
    #             point.point.x = box.pose.position.x
    #             point.point.y = box.pose.position.y
    #             point.point.z = 0.0
    #             try:
    #                 transformed_point = self.tf_buffer.transform(point, "map", rospy.Duration(1.0))
    #                 x = transformed_point.point.x
    #                 y = transformed_point.point.y
    #                 #rospy.loginfo(f"장애물 좌표 변환: livox_frame ({point.point.x:.2f}, {point.point.y:.2f}) -> "
    #                 #              f"map ({x:.2f}, {y:.2f})")
    #             except (tf2_ros.LookupException, tf2_ros.ConnectivityException, tf2_ros.ExtrapolationException) as e:
    #                 rospy.logwarn(f"TF 변환 실패: {e}. 장애물 무시")
    #                 continue

    #             d = self.cal_distance(current_x, current_y, x, y)
    #             rospy.logdebug(f"장애물 감지 시도: 위치=({x:.2f}, {y:.2f}), 거리={d:.2f}, 내 위치 :{current_x}, {current_y}")
    #             if d <= self.influence_range*2:
    #                 self.obstacles.append((d, (x, y)))
    #         except AttributeError as e:
    #             rospy.logwarn(f"장애물 데이터 오류: {e}")
    #             continue
    #     if self.obstacles:
    #         self.obstacles.sort()
    #         self.now_obstacle = True
    #         self.closest_obst = self.obstacles[0][1]
    #         self.now_obst_dist = self.obstacles[0][0]
    #         rospy.loginfo(f"장애물 감지: {len(self.obstacles)}개, 가장 가까운 장애물=({self.closest_obst[0]:.2f}, {self.closest_obst[1]:.2f}), "
    #                       f"거리={self.cal_distance(current_x, current_y, self.closest_obst[0], self.closest_obst[1]):.2f},  내 위치 :{current_x}, {current_y}")
    #     else:
    #         self.now_obstacle = False
    #         self.closest_obst = None
    #         self.now_obst_dist = float('inf')
    #         rospy.loginfo("장애물 없음")
    #     self.publish_obstacles()

    def get_current_position(self):
        if hasattr(self, 'current_x') and hasattr(self, 'current_y'):
            return self.current_x, self.current_y
        return 0.0, 0.0

    def save_path(self, msg):
        point = PointStamped()
        point.header.frame_id = msg.header.frame_id
        #point.header.stamp = msg.header.stamp
        point.header.stamp = rospy.Time.now()
        point.point.x = msg.pose.pose.position.x
        point.point.y = msg.pose.pose.position.y
        point.point.z = 0.0
        try:
            transformed_point = self.tf_buffer.transform(point, "map", rospy.Duration(1.0))
            x = transformed_point.point.x
            y = transformed_point.point.y
            q = msg.pose.pose.orientation
            norm = sqrt(sum(qi * qi for qi in (q.x, q.y, q.z, q.w)))
            if abs(norm - 1.0) > 0.01:
                rospy.logwarn(f"비정상 쿼터니언: norm={norm:.4f}")
                return
            _, _, yaw = euler_from_quaternion((q.x, q.y, q.z, q.w))
            if not self.target_path or \
            self.cal_distance(x, y, self.target_path[-1][0], self.target_path[-1][1]) > self.min_path_distance:
                self.target_path.append((x, y, yaw))
                rospy.loginfo(f"경로 저장: map ({x:.4f}, {y:.4f}), yaw={yaw:.4f}, "
                            f"총 경로 길이: {len(self.target_path)}")
        except (tf2_ros.LookupException, tf2_ros.ConnectivityException, tf2_ros.ExtrapolationException) as e:
            rospy.logwarn(f"TF 변환 실패: {e}. 경로 점 무시")
            return
        self.publish_global_path()

    # def save_path(self, msg):
    #     position = msg.pose.pose.position
    #     orientation = msg.pose.pose.orientation
    #     quaternion = (orientation.x, orientation.y, orientation.z, orientation.w)
    #     try:
    #         norm = sqrt(sum(q * q for q in quaternion))
    #         if abs(norm - 1.0) > 0.01:
    #             rospy.logwarn(f"비정상 쿼터니언: norm={norm:.4f}")
    #             return
    #         _, _, yaw = euler_from_quaternion(quaternion)
    #         if not self.target_path or \
    #            self.cal_distance(position.x, position.y, self.target_path[-1][0], self.target_path[-1][1]) > self.min_path_distance:
    #             self.target_path.append((position.x, position.y, yaw))
    #             rospy.loginfo(f"경로 저장: ({position.x:.4f}, {position.y:.4f}), yaw={yaw:.4f}, "
    #                           f"총 경로 길이: {len(self.target_path)}")
    #             rospy.logdebug(f"target_path: {self.target_path}")
    #     except Exception as e:
    #         rospy.logwarn(f"경로 저장 오류: {e}")


    def move(self, msg):
        if len(self.target_path) < 30:
           # rospy.logwarn("경로 점 부족, /rosbag_odometry 토픽 확인 필요")
            #self.stop_robot()
            return

        current_time = rospy.Time.now()
        if self.previous_time is None:
            self.previous_time = current_time
            return
        dt = (current_time - self.previous_time).to_sec()
        if dt < 0.01:
            dt = 0.01
        self.previous_time = current_time

        current_position = msg.pose.pose.position
        current_x, current_y = current_position.x, current_position.y
        self.current_x, self.current_y = current_x, current_y
        #rospy.loginfo(f"현재 내 위치 x:{current_x:.2f}, y:{current_y:.2f}, "
        #              f"target x:{self.target_path[self.target_index][0]:.2f}, y:{self.target_path[self.target_index][1]:.2f}")
        self.orientation = msg.pose.pose.orientation
        quaternion = (self.orientation.x, self.orientation.y, self.orientation.z, self.orientation.w)
        self.publish_robot_position_marker(current_x, current_y)
        _, _, current_yaw = euler_from_quaternion(quaternion)


        #rospy.loginfo(f"상태: {self.state}, target_index: {self.target_index}, drive_count: {self.drive_count}")
        self.publish_global_path()

        if self.state == "INITIALIZE":
            target_x0, target_y0, target_yaw0 = self.target_path[0]
            distance_to_first = self.cal_distance(current_x, current_y, target_x0, target_y0)
            yaw_diff = self.pid_controller.angle_diff(current_yaw, target_yaw0)
            rospy.loginfo(f"초기화: distance={distance_to_first:.4f}, yaw_diff={yaw_diff:.4f}, "
                          f"current=({current_x:.2f}, {current_y:.2f}), target=({target_x0:.2f}, {target_y0:.2f})")
            if abs(yaw_diff) > 0.1:
                self.twist.angular.z = self.pid_controller.compute(target_yaw0, current_yaw, dt)
                self.twist.linear.x = 0.0
                self.pub.publish(self.twist)
                rospy.loginfo(f"초기화: 방향 조정, angular_z={self.twist.angular.z:.4f}")
                return
            if distance_to_first < 0.5 and abs(yaw_diff) < 0.5:
                self.initialized = True
                self.state = "FOLLOW_PATH"
                self.target_index = 1
                self.local_path = []
                self.pid_controller.reset_integral = True
                rospy.loginfo("초기 위치 확인, 경로 추종 시작")
            else:
                self.stop_robot()
                return
        #우선 시작부터 FOLLOW_PATH
        elif self.state == "FOLLOW_PATH":
            if self.target_index >= len(self.target_path):
                self.state = "RETURN"
                self.pid_controller.reset_integral = True
                self.send_bool_flag = True
                self.local_path = []
                rospy.loginfo("경로 완료, 시작 지점 복귀 시작")
                return

            target_x, target_y, target_yaw = self.target_path[self.target_index]

            distance = self.cal_distance(current_x, current_y, target_x, target_y)
            #rospy.loginfo(f"FOLLOW_PATH: 현재=({current_x:.2f}, {current_y:.2f}), "
            #              f"목표=({target_x:.2f}, {target_y:.2f}), 거리={distance:.2f}")
            
            # if self.target_index > 2 :
            #     angle_to_target = math.atan2(target_y - current_y, target_x - current_x)
            #     yaw_diff = self.pid_controller.angle_diff(angle_to_target, current_yaw)
            #     if yaw_diff < 0.1 :
            #         self.twist.angular.z = self.pid_controller.compute(angle_to_target, current_yaw, dt)
            #         self.twist.linear.x = 0.0
            #         rospy.loginfo("방향 조정 중: 직진 중지")


            if distance < self.distance_threshold:
                self.target_index += 1
                self.pid_controller.reset_integral = True
                self.local_path = []
                rospy.loginfo(f"목표 {self.target_index-1} 도달, 다음 목표로 이동")
                return

            if self.now_obstacle and self.closest_obst:
                dist_to_obst = self.cal_distance(current_x, current_y, self.closest_obst[0], self.closest_obst[1])
                if dist_to_obst <= self.influence_range:
                    rospy.loginfo(f"장애물 회피 시작: 거리={dist_to_obst:.2f}")
                    obst_x, obst_y = self.closest_obst
                    # 장애물 기준으로 가장 가까운 글로벌 경로 인덱스 찾기 ->원래 5였는데 7로 수정
                    obst_closest_idx = self.find_closest_global_waypoint(obst_x, obst_y)
                    #target_idx_dynamic = min(obst_closest_idx + 3, len(self.target_path) - 1)
                    target_idx_dynamic = obst_closest_idx
                    for i in range(obst_closest_idx, len(self.target_path)):
                        tx, ty, _ = self.target_path[i]
                        if self.cal_distance(obst_x, obst_y, tx, ty) > self.influence_range*1.5 :
                            target_idx_dynamic = i
                            break
                    # 지역 경로 목표 설정
                    target_x, target_y, _ = self.target_path[target_idx_dynamic]
                    self.local_path = self.generate_local_path(current_x, current_y, target_x, target_y, obst_x, obst_y)
                    if not self.local_path:
                        rospy.logwarn("로컬 경로 생성 실패")
                        self.stop_robot()
                        return
                    self.target_index = target_idx_dynamic+1
                    self.state = "AVOID_OBSTACLE"
                    self.local_target_index = 0
                    self.current_vel = [self.twist.linear.x * math.cos(current_yaw), self.twist.linear.x * math.sin(current_yaw)]
                    self.now_obst_dist = dist_to_obst
                    self.last_replan_time = rospy.Time.now()
                    self.publish_local_path()
            #        rospy.loginfo(f"로컬 경로 생성: {len(self.local_path)} 포인트")
                    return

            angle_to_target = math.atan2(target_y - current_y, target_x - current_x)
            yaw_diff = self.pid_controller.angle_diff(angle_to_target, current_yaw)
            rospy.loginfo(f"yaw_diff={yaw_diff:.4f}, angle_to_target={angle_to_target:.4f}, current_yaw={current_yaw:.4f}")

            #    self.twist.angular.z = 0.0
            self.twist.angular.z = self.pid_controller.compute(angle_to_target, current_yaw, dt)
            self.twist.linear.x = self.linear_speed
            self.current_vel = [self.twist.linear.x * math.cos(current_yaw), self.twist.linear.x * math.sin(current_yaw)]
            self.pub.publish(self.twist)
        #    rospy.loginfo(f"이동 명령: 선속도={self.twist.linear.x:.2f}, 각속도={self.twist.angular.z:.2f}")
            return

        elif self.state == "AVOID_OBSTACLE":
            #로컬경로를 모두 돌았을경우
            if self.local_target_index >= len(self.local_path) - 1:
                self.state = "FOLLOW_PATH"
                self.pid_controller.reset_integral = True
                self.local_path = []
                self.now_obst_dist = float('inf')
                rospy.loginfo("로컬 경로 완료, 글로벌 경로로 복귀")
                return
            
            # #이거는 장애물 회피중 로컬경로를 다 안돌았음에도 장애물이 거리에서 멀어지면 그자리에서 바로 글로벌패스로 돌아가는 로직
            # if self.now_obstacle and self.closest_obst:
            #     dist_to_obst = self.cal_distance(current_x, current_y, self.closest_obst[0], self.closest_obst[1])
            #     if dist_to_obst > self.influence_range:
            #         self.state = "FOLLOW_PATH"
            #         self.pid_controller.reset_integral = True
            #         self.local_path = []
            #         self.now_obst_dist = float('inf')
            #         self.target_index = self.find_closest_global_waypoint(current_x, current_y)
            #         rospy.loginfo(f"장애물이 멀어짐 (거리={dist_to_obst:.2f}), 글로벌 경로로 복귀")
            #         return
            # else:
            #     # 장애물이 감지되지 않으면 즉시 글로벌 경로로 복귀
            #     self.state = "FOLLOW_PATH"
            #     self.pid_controller.reset_integral = True
            #     self.local_path = []
            #     self.now_obst_dist = float('inf')
            #     self.target_index = self.find_closest_global_waypoint(current_x, current_y)
            #     rospy.loginfo("장애물 없음, 글로벌 경로로 복귀")
            #     return
                
            
            target_x, target_y, _ = self.local_path[self.local_target_index]
            distance = self.cal_distance(current_x, current_y, target_x, target_y)

            #다음 로컬경로로 넘어가야 할 경우
            if distance <= 0.1:
                self.local_target_index += 1
                self.pid_controller.reset_integral = True
                rospy.loginfo(f"다음 로컬 웨이포인트로 이동: {self.local_target_index}/{len(self.local_path)-1}")
                return
            
            # obst_distance = self.cal_distance(current_x, current_y, )
            # #이동도중 장애물보다 멀리 갔을 경우
            # if distance > self.influence_range:
            #     self.local_path = []
            #     dynamic_target_index = self.find_closest_global_waypoint(current_x, current_y)
            #     self.target_index = dynamic_target_index
            #     self.stop_robot()
            #     self.state = "FOLLOW_PATH"
            #     rospy.loginfo("장애물에게서 멀어짐, 글로벌 경로로 복귀")

            #새로운 장애물 발견했을경우
            obst_dist = float('inf')
            closest_obst = None
            if self.obstacles:
                closest_obst = min(self.obstacles, key=lambda o: self.cal_distance(current_x, current_y, o[1][0], o[1][1]))
                obst_dist = self.cal_distance(current_x, current_y, closest_obst[1][0], closest_obst[1][1])
            self.now_obst_dist = obst_dist
#
            if self.now_obstacle and self.closest_obst and (rospy.Time.now() - self.last_replan_time).to_sec() > 3.0 :
            #if self.now_obstacle and self.closest_obst :
                dist_to_obst = self.cal_distance(current_x, current_y, self.closest_obst[0], self.closest_obst[1])
                if dist_to_obst <= self.influence_range:
                    rospy.loginfo(f"장애물 재계획: 거리={dist_to_obst:.2f}")
                    obst_x, obst_y = self.closest_obst
                    # 장애물 기준으로 가장 가까운 글로벌 경로 인덱스 찾기
                    obst_closest_idx = self.find_closest_global_waypoint(obst_x, obst_y)
                    #target_idx_dynamic = min(obst_closest_idx + 3, len(self.target_path) - 1)
                    target_idx_dynamic = obst_closest_idx
                    for i in range(obst_closest_idx, len(self.target_path)):
                        tx, ty, _ = self.target_path[i]
                        if self.cal_distance(obst_x, obst_y, tx, ty) > self.influence_range*1.5 :
                            target_idx_dynamic = i
                            break
                    # 지역 경로 목표 설정
                    target_x, target_y, _ = self.target_path[target_idx_dynamic]
                    self.local_path = self.generate_local_path(current_x, current_y, target_x, target_y, obst_x, obst_y)
                    if not self.local_path:
                        rospy.logwarn("로컬 경로 생성 실패")
                        self.stop_robot()
                        return
                    self.target_index = max(target_idx_dynamic+1, len(self.target_path)-1)
                    self.local_target_index = 0
                    self.last_replan_time = rospy.Time.now()
                    self.publish_local_path()
                    rospy.loginfo(f"로컬 경로 재계획: {len(self.local_path)} 포인트")
                    return
                
            target_x, target_y, _ = self.local_path[self.local_target_index]
            distance = self.cal_distance(current_x, current_y, target_x, target_y)
            angle_to_target = math.atan2(target_y - current_y, target_x - current_x)
            yaw_diff = self.pid_controller.angle_diff(angle_to_target, current_yaw)
            rospy.loginfo(f"yaw_diff={yaw_diff:.4f}, angle_to_target={angle_to_target:.4f}, current_yaw={current_yaw:.4f}")
            
            #이동떄마다 가장 가까운 로컬경로를 찾는거 ->우선 모든 로컬경로를 도는 방식으로
            # closest_idx = 0
            # min_dist = float('inf')
            # for i, (x, y, _) in enumerate(self.local_path):
            #     dist = self.cal_distance(current_x, current_y, x, y)
            #     if dist < min_dist and i > self.local_target_index:
            #         min_dist = dist
            #         closest_idx = i
            # self.local_target_index = closest_idx
            # target_x, target_y, _ = self.local_path[self.local_target_index]
            # distance = self.cal_distance(current_x, current_y, target_x, target_y)


            if abs(yaw_diff) > 1.0:
                self.twist.angular.z = self.pid_controller.compute(angle_to_target, current_yaw, dt)
                self.twist.linear.x = 0.0
                rospy.loginfo("방향 조정 중: 직진 중지")
            else:
                #self.twist.angular.z = 0.0
                self.twist.angular.z = self.pid_controller.compute(angle_to_target, current_yaw, dt)
                self.twist.linear.x = self.linear_speed
            self.current_vel = [self.twist.linear.x * math.cos(current_yaw), self.twist.linear.x * math.sin(current_yaw)]
            self.pub.publish(self.twist)
            self.publish_local_path()
            rospy.loginfo(f"이동 명령: 선속도={self.twist.linear.x:.2f}, 각속도={self.twist.angular.z:.2f}")
            return

        elif self.state == "RETURN":
            if self.send_bool_flag:
                self.send_bool()
                self.send_bool_flag = False
                self.local_path = []
                rospy.loginfo(f"RETURN 상태에서 bool 신호 전송 (drive_count={self.drive_count})")

            go_x, go_y, _ = self.target_path[0]
            distance = self.cal_distance(current_x, current_y, go_x, go_y)
            rospy.loginfo(f"RETURN: 현재=({current_x:.2f}, {current_y:.2f}), "
                          f"목표=({go_x:.2f}, {go_y:.2f}), 거리={distance:.2f}")
            if distance < self.distance_threshold:
                self.drive_count += 1
                self.pid_controller.reset_integral = True
                if self.drive_count >= 2:
                    self.state = "STOP"
                    self.local_path = []
                    rospy.loginfo("2회 주행 완료, 정지 상태로 전환")
                else:
                    self.state = "FOLLOW_PATH"
                    self.target_index = 1
                    self.send_bool_flag = True
                    self.local_path = []
                    rospy.loginfo("시작 지점 도달, 다음 주행 시작")
                self.stop_robot()
                return

            angle_to_target = math.atan2(go_y - current_y, go_x - current_x)
            yaw_diff = self.pid_controller.angle_diff(angle_to_target, current_yaw)
            rospy.loginfo(f"yaw_diff={yaw_diff:.4f}, angle_to_target={angle_to_target:.4f}, current_yaw={current_yaw:.4f}")

            self.twist.angular.z = self.pid_controller.compute(angle_to_target, current_yaw, dt)
            self.twist.linear.x = self.linear_speed
            self.current_vel = [self.twist.linear.x * math.cos(current_yaw), self.twist.linear.x * math.sin(current_yaw)]
            self.pub.publish(self.twist)
            rospy.loginfo(f"이동 명령: 선속도={self.twist.linear.x:.2f}, 각속도={self.twist.angular.z:.2f}")

        elif self.state == "STOP":
            self.stop_robot()
            self.local_path = []
            rospy.loginfo("STOP 상태, 노드 종료")
            rospy.signal_shutdown("Two rounds completed")

    def stop_robot(self):
        self.twist.linear.x = 0.0
        self.twist.angular.z = 0.0
        for _ in range(3):
            self.pub.publish(self.twist)
            #rospy.sleep(0.1)
        rospy.loginfo("로봇 정지")

    def send_bool(self):
        bool_msg = Bool()
        bool_msg.data = True
        self.bool_signal_pub.publish(bool_msg)
        rospy.loginfo("bool 신호 전송")

if __name__ == '__main__':
    try:
        rospy.init_node('robot_controller', anonymous=True)
        controller = RobotController()
        rospy.spin()
    except rospy.ROSInterruptException:
        rospy.loginfo("노드 종료")

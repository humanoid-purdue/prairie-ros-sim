"""Joint trajectory interpolation, logging, ROS messages & signal filtering helpers"""
import sys
print(sys.executable)
try:
    import numpy as np
    import scipy
    from scipy import sparse
except:
    print("Unable to load PY dependencies")

try:
    from geometry_msgs.msg import Point, Pose, Quaternion
    from hrc_msgs.msg import InverseCommand, BipedalCommand
except:
    print("Unable to load ROS dependencies")
import os
import yaml


def makeJointList():
    """
    Load joint names from config/joints_list.yaml and then sort them into lists

    Uses the shared prairie_control directory if it can be found, otherwise using a relative path

    :return: Tuple of all the joint names, movable joint names, and leg joint names
    """
    try:
        from ament_index_python.packages import get_package_share_directory
        joint_path = os.path.join(
                    get_package_share_directory('prairie_control'),
                    "config/joints_list.yaml")
    except:
        joint_path = os.getcwd()[:-7] + "config/joints_list.yaml"
    with open(joint_path, 'r') as infp:
        pid_txt = infp.read()
        joints_dict = yaml.load(pid_txt, Loader = yaml.Loader)
    JOINT_LIST_COMPLETE = []
    JOINT_LIST_MOVABLE = []
    JOINT_LIST_LEG = []
    for c in range(len(joints_dict.keys())):
        JOINT_LIST_COMPLETE += [joints_dict[c]['name']]
        if joints_dict[c]['movable']:
            JOINT_LIST_MOVABLE += [joints_dict[c]['name']]
        if joints_dict[c]['leg']:
            JOINT_LIST_LEG += [joints_dict[c]['name']]
    return JOINT_LIST_COMPLETE, JOINT_LIST_MOVABLE, JOINT_LIST_LEG


def quaternion_rotation_matrix(Q):
    """
    Converts a quaternion into a 3x3 rotation matrix

    :param Q: (4,) a quaternion in (x, y, z, w) form
    :return: (3, 3) rotation matrix
    """
    q0 = Q[3]
    q1 = Q[0]
    q2 = Q[1]
    q3 = Q[2]

    # First row of the rotation matrix
    r00 = 2 * (q0 * q0 + q1 * q1) - 1
    r01 = 2 * (q1 * q2 - q0 * q3)
    r02 = 2 * (q1 * q3 + q0 * q2)

    # Second row of the rotation matrix
    r10 = 2 * (q1 * q2 + q0 * q3)
    r11 = 2 * (q0 * q0 + q2 * q2) - 1
    r12 = 2 * (q2 * q3 - q0 * q1)

    # Third row of the rotation matrix
    r20 = 2 * (q1 * q3 - q0 * q2)
    r21 = 2 * (q2 * q3 + q0 * q1)
    r22 = 2 * (q0 * q0 + q3 * q3) - 1

    # 3x3 rotation matrix
    rot_matrix = np.array([[r00, r01, r02],
                           [r10, r11, r12],
                           [r20, r21, r22]])

    return rot_matrix

# r02 r12 r22
# 2 * ( q0^2 + q3^2 ) - 1

class JointInterpolation:
    """
    Keeps cubic splines of joint position, velocity, torque and centroid state over time
    so a planned trajectory can be sampled at any timestamp
    """

    def __init__(self, joint_num, position_error, velocity_error):
        """
        Sets up empty splines and the tolerances used to accept or reject new trajectories

        :param joint_num: number of joints in the trajectory
        :param position_error: per joint position tolerance used by checkDelta
        :param velocity_error: per joint velocity tolerance used by checkDelta
        """
        self.pos_err = position_error
        self.vel_err = velocity_error
        self.joint_num = joint_num

        self.pos_arr = None
        self.vel_arr = None
        self.timelist = None
        self.cs_pos = None
        self.cs_vel = None
        self.cs_tau = None
        self.cs_centroid = None


        self.consecutive_fails = 0
        self.fail_thresh = 5

    def updateJointState(self, timelist, pos, vel, centroid_vec = None):
        """
        Blends a new trajectory 50/50 with the current splines and keeps it if it stays close enough

        The first trajectory is always accepted. After more than fail_thresh rejections in a row,
        the next one is accepted anyway so the interpolator can't get stuck

        :param timelist: (seq len,) timestamps for each sample
        :param pos: (seq len, joint num) joint positions
        :param vel: (seq len, joint num) joint velocities
        :param centroid_vec: optional (seq len, 13) centroid position, quaternion and velocity
        :return: Tuple of whether the trajectory was accepted, mean position error, and mean velocity error
        """
        #Of shape (seq len, joint num)
        #make existing sequency with cs and interpolate and filter
        if self.cs_pos is not None:
            match_pos = self.cs_pos(timelist)
            match_vel = self.cs_vel(timelist)
            new_pos = pos * 0.5 + match_pos * 0.5
            new_vel = vel * 0.5 + match_vel * 0.5
        else:
            new_pos = pos
            new_vel = vel
        cs_pos = scipy.interpolate.CubicSpline(timelist, new_pos, axis = 0)
        cs_vel = scipy.interpolate.CubicSpline(timelist, new_vel, axis = 0)
        if centroid_vec is not None:
            self.cs_centroid = scipy.interpolate.CubicSpline(timelist, centroid_vec, axis = 0)

        if self.pos_arr is None:
            self.pos_arr = pos
            self.vel_arr = vel
            self.timelist = timelist
            self.cs_pos = cs_pos
            self.cs_vel = cs_vel
            return True, 0, 0
        check_pos = cs_pos(timelist[1])
        check_vel = cs_vel(timelist[1])
        inrange = self.checkDelta(timelist[1], check_pos, check_vel)
        if inrange:
            self.pos_arr = pos
            self.vel_arr = vel
            self.timelist = timelist
            self.cs_pos = cs_pos
            self.cs_vel = cs_vel
            return True, np.mean(np.abs(pos - check_pos)), np.mean(np.abs(vel - check_vel))
        else:
            self.consecutive_fails += 1
            if self.consecutive_fails > self.fail_thresh:
                self.consecutive_fails = 0
                self.pos_arr = pos
                self.vel_arr = vel
                self.timelist = timelist
                self.cs_pos = cs_pos
                self.cs_vel = cs_vel
            return False, np.mean(np.abs(pos - check_pos)), np.mean(np.abs(vel - check_vel))

    def forceUpdateState(self, timelist, pos, vel, tau):
        """
        Always replaces the splines with the new trajectory, ramping from the old one into the new one

        The weight on the new trajectory goes from 0 to 1 over the first half of the samples

        :param timelist: (seq len,) timestamps for each sample
        :param pos: (seq len, joint num) joint positions
        :param vel: (seq len, joint num) joint velocities
        :param tau: (seq len, joint num) joint torques
        """
        if self.cs_pos is not None and self.cs_pos is not None:
            match_pos = self.cs_pos(timelist)
            match_vel = self.cs_vel(timelist)
            match_tau = self.cs_tau(timelist)

            sz = match_pos.shape[0]
            weight_vec = 0.0 + 2 * (( np.arange(sz) - 1 ) / sz )
            weight_vec[weight_vec > 1] = 1
            weight_vec[weight_vec < 0] = 0
            weight_vec = weight_vec[:, None]

            new_pos = pos * weight_vec + match_pos * (1 - weight_vec)
            new_vel = vel * weight_vec + match_vel * (1 - weight_vec)
            new_tau = tau * weight_vec + match_tau * (1 - weight_vec)
        else:
            new_pos = pos
            new_vel = vel
            new_tau = tau
        self.cs_pos = scipy.interpolate.CubicSpline(timelist, new_pos, axis=0)
        self.cs_vel = scipy.interpolate.CubicSpline(timelist, new_vel, axis=0)
        self.cs_tau = scipy.interpolate.CubicSpline(timelist, new_tau, axis=0)

    def updateMixState(self, current_time, timelist, pos, vel, tau):
        """
        Updates the torque spline and refits the position and velocity splines from a new trajectory

        :param current_time: the time right now, used as the start of the blend
        :param timelist: (seq len,) timestamps for each sample
        :param pos: (seq len, joint num) joint positions
        :param vel: (seq len, joint num) joint velocities
        :param tau: (seq len, joint num) joint torques
        """
        self.cs_tau = scipy.interpolate.CubicSpline(timelist, tau, axis=0)
        if self.cs_pos is None or self.cs_vel is None:
            self.cs_pos = scipy.interpolate.CubicSpline(timelist, pos, axis=0)
            self.cs_vel = scipy.interpolate.CubicSpline(timelist, vel, axis=0)
        else:
            new_timelist = np.concatenate([np.array([current_time]), timelist[:]], axis = 0)
            new_timelist = np.sort(np.array(list(set(list(new_timelist)))))
            new_timelist = new_timelist[np.where(new_timelist == current_time)[0][0] : ]

            new_pos = scipy.interpolate.CubicSpline(timelist, pos, axis=0)(new_timelist)
            new_vel = scipy.interpolate.CubicSpline(timelist, vel, axis=0)(new_timelist)

            match_pos = self.cs_pos(new_timelist)
            match_vel = self.cs_vel(new_timelist)
            sz = match_pos.shape[0]
            weight_vec = 0.0 + 2 * ((np.arange(sz) - 1) / sz)
            weight_vec[weight_vec > 1] = 1
            weight_vec[weight_vec < 0] = 0
            weight_vec = weight_vec[:, None]

            new_pos = new_pos * weight_vec + match_pos * (1 - weight_vec)
            new_vel = new_vel * weight_vec + match_vel * (1 - weight_vec)

            self.cs_pos = scipy.interpolate.CubicSpline(timelist, pos, axis=0)
            self.cs_vel = scipy.interpolate.CubicSpline(timelist, vel, axis=0)

    def updateX(self, timelist, x):
        """
        Splits a full state trajectory into centroid and joint parts and passes it to updateJointState

        :param timelist: (seq len,) timestamps for each sample
        :param x: (seq len, 13 + 2 * joint num) states laid out as
            [centroid pos & quat (7), joint pos, centroid vel (6), joint vel]
        :return: Same tuple as updateJointState
        """
        centroid_pos = x[:, 0:7]
        pos = x[:, 7:7 + self.joint_num]
        centroid_vel = x[:, 7 + self.joint_num: 13 + self.joint_num]
        vel = x[:, 13 + self.joint_num:]
        centroid = np.concatenate([centroid_pos, centroid_vel], axis = 1)
        return self.updateJointState(timelist, pos, vel, centroid_vec = centroid)


    def checkDelta(self, check_time, pos, vel):
        """
        Compares a position and velocity against the current splines at a given time

        :param check_time: timestamp to sample the current splines at
        :param pos: (joint num,) joint positions to compare
        :param vel: (joint num,) joint velocities to compare
        :return: True if no joint's position or velocity falls within the error tolerances
        """
        check_pos = self.cs_pos(check_time)
        check_vel = self.cs_vel(check_time)
        pc = np.sum(np.abs(pos - check_pos) < self.pos_err)
        vc = np.sum(np.abs(vel - check_vel) < self.vel_err)
        return pc == 0 and vc == 0

    def getInterpolation(self, timestamp, pos_delta = 0):
        """
        Samples the splines at a timestamp

        :param timestamp: time (or array of times) to sample at
        :param pos_delta: extra time offset applied only to the position sample
        :return: Tuple of position and velocity, plus torque if a torque spline exists
        """
        pos = self.cs_pos(timestamp + pos_delta)
        vel = self.cs_vel(timestamp)
        if self.cs_tau is None:
            return pos, vel
        else:
            tau = self.cs_tau(timestamp)
            return pos, vel, tau

    def getX(self, t):
        """
        Builds a full state vector at time t with the centroid quaternion normalized

        :param t: time to sample at
        :return: (13 + 2 * joint num,) state laid out the same way as updateX expects
        """
        pos, vel = self.getInterpolation(t)
        centroid = self.cs_centroid(t)
        centroid[3:7] = centroid[3:7] / (np.sum(centroid[3:7] ** 2) ** 0.5)
        x0 = np.concatenate([centroid[:7], pos, centroid[7:], vel], axis=0)
        return x0

    def getSeedX(self, timestamps):
        """
        Builds a state vector for each timestamp, used to seed the solver

        :param timestamps: list of times to sample at
        :return: List of state vectors from getX
        """
        x = []
        for t in timestamps:
            x0 = self.getX(t)
            x += [x0]
        return x

    def hasHistory(self):
        """
        :return: True once position and velocity splines have been made
        """
        return not(self.cs_pos is None or self.cs_vel is None)


class JointSpaceFilter:
    """
    Smooths incoming joint trajectories into cubic splines and keeps a short
    history of recent state and torque samples
    """

    def __init__(self, joint_num, position_error, velocity_error):
        """
        Sets up empty splines and sample buffers

        :param joint_num: number of joints in the trajectory
        :param position_error: currently unused
        :param velocity_error: currently unused
        """

        self.timelist = None
        self.cs_pos = None
        self.cs_vel = None
        self.cs_tau = None

        self.joint_num = joint_num

        self.max_points = 100

        self.state_samples = np.zeros([0, joint_num * 2])
        self.tau_samples = np.zeros([0, joint_num])

        self.A = np.zeros([joint_num, joint_num * 2])
        self.B = np.zeros([joint_num])

    def getInterpolation(self, pos, vel, timestamp):
        """
        Samples the position, velocity and torque splines

        Also looks up the stored sample closest to the given position, though that isn't used in the output yet

        :param pos: (joint num,) current joint positions
        :param vel: (joint num,) current joint velocities
        :param timestamp: (n,) array of times to sample at
        :return: Tuple of positions, velocities and torques, each (n, joint num)
        """
        state_r = np.concatenate([pos, vel], axis = 0)
        error = np.linalg.norm(self.state_samples[:, :self.joint_num] - state_r[:self.joint_num], axis = 1)
        index = np.argmin(error)
        ref = self.tau_samples[index, :]
        weight = 0.5 + 0.0 * np.arange(timestamp.shape[0]) / timestamp.shape[0]
        weight[weight > 1] = 1

        pos = self.cs_pos(timestamp)
        vel = self.cs_vel(timestamp)
        tau = self.cs_tau(timestamp) # * weight[:, None] + np.tile(ref[None, :], [timestamp.shape[0], 1]) * (1 - weight)[:, None]


        return pos, vel, tau

    def hasHistory(self):
        """
        :return: True once position, velocity and torque splines have been made
        """
        return not(self.cs_pos is None or self.cs_vel is None or self.cs_tau is None)



    def updateMixState(self, current_time, timelist, pos, vel, tau):
        """
        Saves the new samples and blends the new trajectory into the current splines

        The weight on the new trajectory goes from 0 to 1 over the first half of the samples,
        starting from current_time

        :param current_time: the time right now, used as the start of the blend
        :param timelist: (seq len,) timestamps for each sample
        :param pos: (seq len, joint num) joint positions
        :param vel: (seq len, joint num) joint velocities
        :param tau: (seq len, joint num) joint torques
        """
        state = np.concatenate([np.array(pos[1:, :]), np.array(vel[1:, :])], 1)
        self.state_samples = np.concatenate([state, self.state_samples], axis = 0)
        self.tau_samples = np.concatenate([tau[1:, :], self.tau_samples], axis = 0)
        if self.state_samples.shape[0] > self.max_points:
            self.state_samples = self.state_samples[:self.max_points, :]
            self.tau_samples = self.tau_samples[:self.max_points, :]
        self.cs_tau = scipy.interpolate.CubicSpline(timelist[:], tau[:, :], axis = 0)

        if self.cs_pos is None or self.cs_vel is None:
            self.cs_pos = scipy.interpolate.CubicSpline(timelist, pos, axis=0)
            self.cs_vel = scipy.interpolate.CubicSpline(timelist, vel, axis=0)
        else:
            new_timelist = np.concatenate([np.array([current_time]), timelist[:]], axis = 0)
            new_timelist = np.sort(np.array(list(set(list(new_timelist)))))
            new_timelist = new_timelist[np.where(new_timelist == current_time)[0][0] : ]

            new_pos = scipy.interpolate.CubicSpline(timelist, pos, axis=0)(new_timelist)
            new_vel = scipy.interpolate.CubicSpline(timelist, vel, axis=0)(new_timelist)

            match_pos = self.cs_pos(new_timelist)
            match_vel = self.cs_vel(new_timelist)
            sz = match_pos.shape[0]
            weight_vec = 0.0 + 2 * ((np.arange(sz) - 1) / sz)
            weight_vec[weight_vec > 1] = 1
            weight_vec[weight_vec < 0] = 0
            weight_vec = weight_vec[:, None]

            new_pos = new_pos * weight_vec + match_pos * (1 - weight_vec)
            new_vel = new_vel * weight_vec + match_vel * (1 - weight_vec)

            self.cs_pos = scipy.interpolate.CubicSpline(new_timelist, new_pos, axis=0)
            self.cs_vel = scipy.interpolate.CubicSpline(new_timelist, new_vel, axis=0)

class SignalFilter:
    """
    4th order Butterworth low-pass filter that runs on each channel one sample at a time
    """

    def __init__(self, params, freq, cutoff):
        """
        Makes the filter and the starting filter state for each channel

        :param params: number of channels to filter
        :param freq: sample rate in Hz
        :param cutoff: cutoff frequency in Hz
        """
        #self.b, self.a = scipy.signal.butter(4, cutoff, btype='low', analog=False, fs = freq)
        nyquist = 0.5 * freq
        normal_cutoff = cutoff / nyquist
        self.sos = scipy.signal.butter(4, normal_cutoff, btype='low', analog=False, output='sos')
        self.zi = []
        self.y = np.zeros(params)
        for c in range(params):
            self.zi += [scipy.signal.sosfilt_zi(self.sos)]


    def update(self, vec):
        """
        Feeds one new sample per channel through the filter

        :param vec: (params,) newest raw values
        """
        for c in range(vec.shape[0]):
            filtered_point, self.zi[c] = scipy.signal.sosfilt(self.sos, vec[c:c+1], zi=self.zi[c], axis = 0)
            self.y[c] = filtered_point[0]
    def get(self):
        """
        :return: (params,) latest filtered values
        """
        return self.y

class CSVDump:
    """
    Keeps a rolling window of the last 5000 samples for a few named signals and saves them to CSV
    """

    def __init__(self, params, name_list):
        """
        Sets up an empty buffer for each signal

        :param params: number of values per signal in each sample
        :param name_list: names of the signals, also used as the CSV file names
        """
        self.abs_path = "/home/aurum/RosProjects/prairie/datadump"
        self.name_list = name_list
        self.max_num = 5000
        self.arr = np.zeros([self.max_num, params , len(name_list)])

    def update(self, vecs):
        """
        Adds a new sample to the end of the buffer, dropping the oldest one

        :param vecs: list of (params,) vectors, one per name in name_list
        """
        self.arr = np.roll(self.arr, -1, axis = 0)
        for c in range(len(vecs)):
            self.arr[-1, :, c] = vecs[c]

    def save(self):
        """
        Writes each signal to <name>.csv in abs_path, if that folder exists
        """
        if os.path.exists(self.abs_path):
            for c in range(len(self.name_list)):
                name = self.name_list[c]
                path = self.abs_path + "/{}.csv".format(name)
                np.savetxt(path, self.arr[:, :, c], delimiter = ',')

class discreteIntegral:
    """
    Running integral of a vector over time
    """

    def __init__(self, params):
        """
        :param params: length of the vector being integrated
        """
        self.integral = np.zeros([params])
        self.prev_time = -1
    def update(self, timestamp, x):
        """
        Adds x times the elapsed time to the integral. The first call just records the start time

        :param timestamp: current time
        :param x: (params,) value to integrate
        :return: (params,) integral so far
        """
        if self.prev_time == -1:
            self.prev_time = timestamp
        else:
            self.integral += x * (timestamp - self.prev_time)
        return self.integral


def makeFwdTraj(current_state, target):
    """
    Makes a 100 step trajectory that moves a single joint toward a target by 0.001 each step,
    holding at the target once it gets there

    :param current_state: current joint position
    :param target: target joint position
    :return: Tuple of (100,) positions and (100,) velocities, assuming 1 ms between steps
    """
    delta = target - current_state
    delta_range = (np.arange(100) + 1) * 0.001
    if delta > 0:
        delta_list = delta - delta_range
        delta_list[delta_list < 0] = 0
    else:
        delta_list = delta + delta_range
        delta_list[delta_list > 0] = 0
    new_pos = delta_list + current_state
    new_vel = ( new_pos[1:] - new_pos[:-1] ) / 0.001
    new_vel = np.concatenate([new_vel, np.array([0])], axis = 0)
    return new_pos, new_vel

def makePose(pos, rot):
    """
    Builds a ROS Pose message from a position and quaternion

    :param pos: (3,) position in (x, y, z) form
    :param rot: (4,) a quaternion in (x, y, z, w) form
    :return: geometry_msgs Pose
    """
    pose = Pose()
    point = Point()
    point.x = float(pos[0])
    point.y = float(pos[1])
    point.z = float(pos[2])
    orien = Quaternion()
    orien.x = float(rot[0])
    orien.y = float(rot[1])
    orien.z = float(rot[2])
    orien.w = float(rot[3])
    pose.position = point
    pose.orientation = orien

    return pose

def np2Point(arr):
    """
    Builds a ROS Point message from an array

    :param arr: (3,) position in (x, y, z) form
    :return: geometry_msgs Point
    """
    a = Point()
    a.x = arr[0]
    a.y = arr[1]
    a.z = arr[2]
    return a


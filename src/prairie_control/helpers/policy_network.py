"""
Run the trained walking policy.

The policy is a neural network trained in simulation (with Brax) to make the
robot walk. Each control step, it takes the robot's recent sensor readings and a
speed command, and returns a target angle for each of the 18 joints.

The motors move each joint toward its target like a spring with a damper. kp sets
how stiff the spring is, kd sets how much the damper slows the joint down, and
tau_limit caps the torque each joint may use.
"""

import numpy as np
import math
import time
import jax.numpy as jnp
import jax
from brax import math
from ts_networks import make_ppo_networks, make_inference_fn
#from lstm import HIDDEN_SIZE, DEPTH
from brax.io import html, mjcf, model
import os
from ament_index_python.packages import get_package_share_directory
from brax.training.acme import running_statistics
policy_path = os.path.join(
            get_package_share_directory('prairie_control'),
            "walk_policy")

home_pose = np.array([-0.698132,
                        0,
                        0,
                        1.22173,
                        -0.523599,
                        0,
                        -0.698132,
                        0,
                        0,
                        1.22173,
                        -0.523599, 0,
                        0, 0.05, 0,
    0, -0.05, 0])

kp = jnp.array([35., 25., 25., 35., 35., 25.,
                35., 25., 25., 35., 35., 25.,
                15., 15., 15.,
                15., 15., 15.])
kd = jnp.array([2., 1., 1., 2., 2., 1.,
                       2., 1., 1., 2., 2., 1.,
                       1., 1., 1.,
                       1., 1., 1.,])

a = 20.
tau_limit = jnp.array([2 * a, a ,a , 2 * a, 2 * a, a,
                      2 * a, a ,a , 2 * a, 2 * a, a,
                      a, a, a,
                      a, a, a])


network_factory_params = {
    "emb_dim":64,
    "max_len":50,
    "num_layers":1,
    "num_heads":8,
    "mlp_dim":256,
    "value_hidden_layer_sizes":(512, 256, 256, 128),
    "policy_obs_key": "history",
    "value_obs_key":"privileged_state"
}

def makeIFN():
    """
    Build the network with the same shape it had during training.

    The network reads the last 50 steps of 67 values each and outputs one value
    per joint (18). Inputs are normalized using statistics saved with the trained
    weights.

    :return: A function that takes the saved weights and returns the policy
        function, which maps (observation dict, random key) to (action, extra info).
    """
    import functools
    network_factory = functools.partial(
        make_ppo_networks,
        **network_factory_params
    )
    # normalize = running_statistics.normalize
    #normalize = lambda x, y: x
    normalize = running_statistics.normalize
    obs_size = 67 * 50#env.observation_size
    ppo_network = network_factory(
        obs_size, 18, preprocess_observations_fn=normalize
    )
    make_inference_fn_ = make_inference_fn(ppo_network)
    return make_inference_fn_

def tanh2Action(action: jnp.ndarray):
    """
    Turn the network's output into target joint angles.

    The network outputs values around -1 to 1. Each value is multiplied by 1.5 and
    added to the home pose, so 0 means "stay at the home pose".

    :param action: (18,) Raw network output.
    :return: (18,) Target joint angles in radians.
    """
    #pos_sp = ((pos_t + 1) * (top_limit - bottom_limit) / 2 + bottom_limit)
    pos_sp = action * 1.5 + home_pose

    return pos_sp

def scale_action(action, joint_pos, joint_vel):
    """
    Move target angles closer to the current angles if they would need too much torque.

    The motor torque is kp * (target - position) - kd * velocity. Any target that
    would push this past tau_limit is clipped to the nearest target that stays
    within the limit.

    :param action: (18,) Target joint angles in radians.
    :param joint_pos: (18,) Current joint angles in radians.
    :param joint_vel: (18,) Current joint speeds in radians per second.
    :return: (18,) Target joint angles that stay within the torque limit.
    """
    # Return closest action (joint positions) such that
    # torque = kp*(action - joint_pos) - kd*joint_vel lies within +/- tau_limit
    a = jnp.asarray(action)
    q = jnp.asarray(joint_pos)
    dq = jnp.asarray(joint_vel)

    # Compute feasible action interval per joint
    # x_min <= action <= x_max ensures |torque| <= tau_limit
    eps = 1e-8
    kp_safe = jnp.maximum(kp, eps)
    x_min = q + (-tau_limit + kd * dq) / kp_safe
    x_max = q + ( tau_limit + kd * dq) / kp_safe

    # Clamp to nearest feasible action
    a_clamped = jnp.clip(a, x_min, x_max)
    return a_clamped
    

class walk_policy():
    """
    Run the walking network step by step and keep the state it needs between steps.

    Between calls it keeps the last 50 inputs, the last action, and a gait clock.
    The gait clock tracks where each leg is in its step. The two legs are half a
    step apart.
    """

    def __init__(self, t = 0.0):
        """
        Load the trained weights and prepare the network to run.

        Weights are loaded from walk_policy/walk_policy_trans_acc_low_pd in the
        prairie_control share folder.

        :param t: Current time in seconds. Used to measure time between steps.
        """
        make_inference_fn = makeIFN()
        saved_params = model.load_params(
            policy_path + '/walk_policy_trans_acc_low_pd'
        )
        inference_fn = make_inference_fn(saved_params)
        self.jit_inference_fn = jax.jit(inference_fn)
        self.rng = jax.random.PRNGKey(0)
        self.prev_action = jnp.zeros([18])
        self.action_history = jnp.zeros([50, 67])
        self.phase = np.array([0., np.pi])
        self.prev_t = t

    def reinit(self, t = 0.0):
        """
        Clear the input history, last action, and gait clock.

        Use this before walking starts, so old readings from another mode do not
        affect the first steps. gz_policy and real_policy call it on every step
        while the robot is not in walk mode.

        :param t: Current time in seconds.
        """
        self.action_history = jnp.zeros([50, 67])
        self.prev_action = jnp.zeros([18])
        self.phase = np.array([0., np.pi])
        self.prev_t = t

    def apply_net(self, 
                  joint_pos, 
                  joint_vel, 
                  angvel,  
                  lin_acc, 
                  cmd,
                  t):
        """
        Run one step of the walking network.

        This moves the gait clock forward at 1.35 cycles per second, adds the newest
        readings to the history, and runs the network. If the command is close to
        zero, the gait clock is reset so the robot stops stepping.

        :param joint_pos: (18,) Joint angles in radians.
        :param joint_vel: (18,) Joint speeds in radians per second.
        :param angvel: (3,) Body turning speed from the IMU, in radians per second.
        :param lin_acc: (3,) Body acceleration from the IMU.
        :param cmd: (3,) Speed command (forward speed, sideways speed, turning speed).
        :param t: Current time in seconds.
        :return: (18,) Target joint angles in radians, limited by scale_action.
        """
        dt = t - self.prev_t
        self.prev_t = t
        
        phase = 2 * np.pi * dt * 1.35
        self.phase += phase
        self.phase = np.mod(self.phase, jnp.pi * 2)


        position = jnp.array(joint_pos) - home_pose
        velocity = jnp.array(joint_vel)
        angvel = jnp.array(angvel)
        #grav_vec = jnp.array(grav_vec)
        acc = jnp.array(lin_acc)
        
        # If norm of command is small, halt phase
        if (jnp.linalg.norm(cmd) < 0.1):
            self.phase = np.array([0., np.pi])

        phase_clock = jnp.array([jnp.cos(self.phase[0]), jnp.cos(self.phase[1]),
                             jnp.sin(self.phase[0]), jnp.sin(self.phase[1])])
        #print("awfaefaw", linvel, angvel, grav_vec, position, velocity, phase_clock, cmd)
        obs = jnp.concatenate([angvel, acc,
                           cmd, position, velocity,  self.prev_action, phase_clock
                           ])
        self.action_history = jnp.roll(self.action_history, shift=1, axis=0)
        self.action_history = self.action_history.at[0, :].set(obs)

        act_rng, self.rng = jax.random.split(self.rng)

        net_obs = self.action_history.reshape(-1)
        net_obs = {"history": net_obs,}
        raw_action, _ = self.jit_inference_fn(net_obs, act_rng)
        self.prev_action = raw_action
        act = tanh2Action(raw_action)
        act = scale_action(act, joint_pos, joint_vel)
        return act

import torch
import torch.optim as optim
from tensorboardX import SummaryWriter
import os
os.environ.setdefault("MUJOCO_GL", "osmesa")
import numpy as np
import pandas as pd
from math import ceil
from collections import OrderedDict
from scipy.spatial.distance import pdist, squareform
from scipy.sparse.csgraph import minimum_spanning_tree

import algo.utils as utils
import algo.higl as higl
from algo.models import ANet
from algo.fkm import FKMInterface

import gym
from goal_env import *
from goal_env.mujoco import *
import ogbench

from envs import EnvWithGoal, TrainTestWrapper, OpenAIFetch

from scipy.spatial import ConvexHull, QhullError
from sklearn.neighbors import NearestNeighbors
from scipy.special import digamma
from math import log, pi
from scipy.special import gamma
from pathlib import Path


def evaluate_policy(env,
                    env_name,
                    manager_policy,
                    controller_policy,
                    calculate_controller_reward,
                    ctrl_rew_scale,
                    manager_propose_frequency=10,
                    eval_idx=0,
                    eval_episodes=5,
                    goal_dim=2,
                    ):
    print("Starting evaluation number {}...".format(eval_idx))
    env.evaluate = True

    with torch.no_grad():
        avg_reward = 0.
        avg_controller_rew = 0.
        global_steps = 0
        goals_achieved = 0
        if "Ant" in env_name or 'Fetch' in env_name or 'Pusher' in env_name or 'Reacher' in env_name:
            for eval_ep in range(eval_episodes):
                obs = env.reset()
                goal = obs["desired_goal"]
                goal_dim = goal.shape[0]
                achieved_goal = obs["achieved_goal"]
                state = obs["observation"]
                
                done = False
                step_count = 0
                env_goals_achieved = 0
                while not done:
                    if step_count % manager_propose_frequency == 0:
                        subgoal = manager_policy.sample_goal(state, goal)
    
                    step_count += 1
                    global_steps += 1
                    action = controller_policy.select_action(state, subgoal)
                    new_obs, reward, done, info = env.step(action)
                    goal = new_obs["desired_goal"]
                    new_achieved_goal = new_obs['achieved_goal']
                    new_state = new_obs["observation"]
                    is_success = info['is_success']
                    if is_success:
                        env_goals_achieved += 1
                        goals_achieved += 1
                        done = True
    
                    avg_reward += reward
                    avg_controller_rew += calculate_controller_reward(achieved_goal, subgoal, new_achieved_goal,
                                                                      ctrl_rew_scale, action)
                    subgoal = controller_policy.subgoal_transition(achieved_goal, subgoal, new_achieved_goal)
                    state = new_state
                    achieved_goal = new_achieved_goal
                    
            avg_reward /= eval_episodes
            avg_controller_rew /= global_steps
            avg_step_count = global_steps / eval_episodes
            avg_env_finish = goals_achieved / eval_episodes
            
            env.evaluate = False
            final_x = new_obs["observation"][0]
            final_y = new_obs["observation"][1]
    
            final_subgoal_x = subgoal[0]
            final_subgoal_y = subgoal[1]
            try:
                final_z = new_obs["observation"][2]
                final_subgoal_z = subgoal[2]
            except IndexError:
                final_z = 0
                final_subgoal_z = 0
        else:
            for task_id in [1, 2, 3, 4, 5]:
                for eval_ep in range(eval_episodes):
                    obs, info = env.reset(options=dict(
                                task_id=task_id,
                                render_goal=False,
                            ))
                    goal = info['goal']
                    goal_dim = goal.shape[0]
                    achieved_goal = obs[:goal_dim]
                    state = obs
                    
                    done = False
                    step_count = 0
                    env_goals_achieved = 0
                    while not done:
                        if step_count % manager_propose_frequency == 0:
                            subgoal = manager_policy.sample_goal(state, goal)
        
                        step_count += 1
                        global_steps += 1
                        action = controller_policy.select_action(state, subgoal)
                        new_obs, reward, terminated, truncated, info = env.step(action)                                                      
                        is_success = bool(info.get("success", terminated))
                        done = bool(terminated) or bool(truncated)
                        new_achieved_goal = new_obs[:goal_dim]
                        new_state = new_obs
                        if is_success:
                            env_goals_achieved += 1
                            goals_achieved += 1
                            done = True
        
                        avg_reward += reward
                        avg_controller_rew += calculate_controller_reward(achieved_goal, subgoal, new_achieved_goal,
                                                                          ctrl_rew_scale, action)
                        subgoal = controller_policy.subgoal_transition(achieved_goal, subgoal, new_achieved_goal)
                        state = new_state
                        achieved_goal = new_achieved_goal
            avg_reward /= (eval_episodes*5)
            avg_controller_rew /= global_steps
            avg_step_count = global_steps / (eval_episodes*5)
            avg_env_finish = goals_achieved / (eval_episodes*5)
            
            final_x = new_obs[0]
            final_y = new_obs[1]
    
            final_subgoal_x = subgoal[0]
            final_subgoal_y = subgoal[1]
            try:
                final_z = new_obs[2]
                final_subgoal_z = subgoal[2]
            except IndexError:
                final_z = 0
                final_subgoal_z = 0

        return avg_reward, avg_controller_rew, avg_step_count, avg_env_finish, \
               final_x, final_y, final_z, \
               final_subgoal_x, final_subgoal_y, final_subgoal_z

def compute_coverage(points):
    X = np.asarray(points, dtype=np.float64)
    if X.size == 0:
        return 0.0
    if X.ndim == 1:
        X = X.reshape(-1, 1)
    if X.ndim != 2: # malformed inputs
        return 0.0
    X = X[np.all(np.isfinite(X), axis=1)]
    X = np.unique(X, axis=0)
    n_points, spatial_dim = X.shape
    if n_points == 0 or spatial_dim == 0:
        return 0.0
    if spatial_dim == 1:
        if n_points < 2:
            return 0.0
        return float(np.max(X[:, 0]) - np.min(X[:, 0]))
    if n_points <= spatial_dim:
        return 0.0
    centered = X - X.mean(axis=0, keepdims=True)
    affine_rank = np.linalg.matrix_rank(centered)
    if affine_rank < spatial_dim:
        return 0.0
    try:
        coverage = float(ConvexHull(X).volume)
        return coverage if np.isfinite(coverage) else 0.0
    except (QhullError, ValueError, FloatingPointError):
        return 0.0

def knn_entropy(achieved_goal_seq, k=3):
    X = np.array(achieved_goal_seq)
    if X.ndim == 1:
        X = X.reshape(-1, 1)
    n, d = X.shape
    if n <= 1:
        return 0.0
    k = min(k, n - 1)
    nbrs = NearestNeighbors(n_neighbors=k + 1).fit(X)
    distances, _ = nbrs.kneighbors(X)
    r = distances[:, k]
    r = np.maximum(r, 1e-12)
    c_d = (pi ** (d / 2)) / gamma(d / 2 + 1)
    entropy = (
        digamma(n)
        - digamma(k)
        + log(c_d)
        + d * np.mean(np.log(r))
    )
    return entropy
    
def compute_mst_branch_score(achieved_goal_seq, jitter_rho=2.0):
    points = np.asarray(achieved_goal_seq, dtype=np.float64)

    if points.ndim == 1:
        points = points.reshape(-1, 1)

    finite_mask = np.all(np.isfinite(points), axis=1)
    points = points[finite_mask]
    n = len(points)

    if n <= 3:
        return 0.0

    step_lengths = np.linalg.norm(np.diff(points, axis=0), axis=1)
    step_lengths = step_lengths[np.isfinite(step_lengths)]
    positive_steps = step_lengths[step_lengths > 1e-12]
    if len(positive_steps) == 0:
        return 0.0

    jitter_eps = float(jitter_rho * np.median(positive_steps))

    try:
        dist_mat = squareform(pdist(points, metric="euclidean"))
        mst = minimum_spanning_tree(dist_mat).tocoo()

        if len(mst.data) == 0:
            return 0.0

        adj = [[] for _ in range(n)]
        for i, j, w in zip(mst.row, mst.col, mst.data):
            i = int(i)
            j = int(j)
            w = float(w)
            if w <= 0.0 or not np.isfinite(w):
                continue
            adj[i].append((j, w))
            adj[j].append((i, w))

        if all(len(neigh) == 0 for neigh in adj):
            return 0.0

        def farthest_from(src):
            visited = np.zeros(n, dtype=bool)
            parent = np.full(n, -1, dtype=np.int64)
            dist = np.zeros(n, dtype=np.float64)
            stack = [src]
            visited[src] = True
            far_node = src
            far_dist = 0.0

            while stack:
                u = stack.pop()
                if dist[u] > far_dist:
                    far_node = u
                    far_dist = float(dist[u])
                for v, w in adj[u]:
                    if not visited[v]:
                        visited[v] = True
                        parent[v] = u
                        dist[v] = dist[u] + w
                        stack.append(v)
            return far_node, far_dist, parent

        # Weighted tree diameter path.
        a, _, _ = farthest_from(0)
        b, _, parent = farthest_from(a)

        diameter_nodes = []
        cur = b
        while cur != -1:
            diameter_nodes.append(cur)
            if cur == a:
                break
            cur = int(parent[cur])

        if len(diameter_nodes) <= 1:
            return 0.0

        spine_nodes = set(diameter_nodes)
        spine_edges = set()
        for u, v in zip(diameter_nodes[:-1], diameter_nodes[1:]):
            spine_edges.add(frozenset((int(u), int(v))))

        branch_score = 0.0

        # Each non-spine subtree attached to the diameter path is one side branch.
        for root in spine_nodes:
            for child, w0 in adj[root]:
                edge_key = frozenset((int(root), int(child)))
                if edge_key in spine_edges:
                    continue

                # Traverse away from the spine. If child is itself a spine node,
                # this is a diameter edge already skipped above; otherwise it is
                # the root of a side branch.
                if child in spine_nodes:
                    continue

                max_depth = float(w0)
                stack = [(child, root, float(w0))]
                while stack:
                    u, parent_u, depth_u = stack.pop()
                    if depth_u > max_depth:
                        max_depth = float(depth_u)
                    for v, w in adj[u]:
                        if v == parent_u or v in spine_nodes:
                            continue
                        stack.append((v, u, depth_u + float(w)))

                branch_score += max(max_depth - jitter_eps, 0.0)

        return float(branch_score)

    except Exception as e:
        print(f"[Warning] Failed to compute MST score: {e}")
        return 0.0


def finalize_manager_transition(mt, next_state, next_achieved_goal, done_flag, c, action_dim):
    mt['next_state'] = next_state
    mt['next_achieved_goal'] = next_achieved_goal
    mt['done'] = float(done_flag)

    seq_len = len(mt['actions_seq'])
    assert seq_len <= c
    
    pad_len = c - seq_len

    if pad_len > 0:
        last_state = mt['state_seq'][-1]
        last_ag = mt['achieved_goal_seq'][-1]
        zero_action = np.zeros(action_dim, dtype=np.float32)

        mt['actions_seq'] = mt['actions_seq'] + [zero_action.copy() for _ in range(pad_len)]
        mt['state_seq'] = mt['state_seq'] + [last_state.copy() for _ in range(pad_len)]
        mt['achieved_goal_seq'] = mt['achieved_goal_seq'] + [last_ag.copy() for _ in range(pad_len)]

    mt['seq_len'] = seq_len
    mt['seq_mask'] = np.array([1.0] * seq_len + [0.0] * (c - seq_len), dtype=np.float32)

    assert len(mt['actions_seq']) == c
    assert len(mt['state_seq']) == c + 1
    assert len(mt['achieved_goal_seq']) == c + 1

    return mt

def run_higl(args):
    #os.environ['MUJOCO_GL'] = 'egl'
    if not os.path.exists("./results"):
        os.makedirs("./results")
    if args.save_models and not os.path.exists(args.save_dir):
        os.makedirs(args.save_dir)
    if not os.path.exists(args.log_dir):
        os.makedirs(args.log_dir)
    if not os.path.exists(os.path.join(args.log_dir, args.algo)):
        os.makedirs(os.path.join(args.log_dir, args.algo))
    if not os.path.exists(os.path.join(args.log_dir, args.algo, args.sparse_rew_type)):
        os.makedirs(os.path.join(args.log_dir, args.algo, args.sparse_rew_type))
    output_dir = os.path.join(args.log_dir, args.algo, args.sparse_rew_type)
    print("Logging in {}".format(output_dir))

    if args.save_models:
        import pickle
        with open("{}/{}_{}_{}_{}_opts.pkl".format(args.save_dir, args.env_name, args.algo, args.sparse_rew_type, args.seed), "wb") as f:
            pickle.dump(args, f)
    
    ogbench_flag = False
    if "Ant" in args.env_name:
        if "Bottleneck" in args.env_name:
            step_style = args.reward_shaping == 'sparse'
            _train_env = gym.make(args.env_name, sparse_style=step_style, evaluate=False)
            _test_env = gym.make(args.env_name, sparse_style=step_style, evaluate=True)
            env = TrainTestWrapper(_train_env, _test_env)
        else:
            step_style = args.reward_shaping == 'sparse'
            env = EnvWithGoal(gym.make(args.env_name
                                       , stochastic_xy=args.stochastic_xy
                                       , stochastic_sigma=args.stochastic_sigma
                                       ), env_name=args.env_name, step_style=step_style)
    elif 'Fetch' in args.env_name:
        env = gym.make(args.env_name, reward_type=args.reward_shaping)
        if args.env_name in ["FetchPickAndPlace-v1", "FetchPush-v1"]:
            env = gym.wrappers.TimeLimit(env.env, max_episode_steps=100)
            env = OpenAIFetch(env, args.env_name)
    elif 'Pusher' in args.env_name or 'Reacher' in args.env_name:
        env = gym.make(args.env_name, reward_shaping=args.reward_shaping)
    else:
        env = ogbench.make_env_and_datasets(args.env_name, env_only=True)
        ogbench_flag = True

    max_action = float(env.action_space.high[0])
    train_ctrl_policy_noise = args.train_ctrl_policy_noise
    train_ctrl_noise_clip = args.train_ctrl_noise_clip

    train_man_policy_noise = args.train_man_policy_noise
    train_man_noise_clip = args.train_man_noise_clip

    if args.absolute_goal:
        no_xy = False
    else:
        if "Point" in args.env_name or "Ant" in args.env_name:
            no_xy = True
        else:
            no_xy = False
    if "Ant" in args.env_name or 'Fetch' in args.env_name or 'Pusher' in args.env_name or 'Reacher' in args.env_name:
        obs = env.reset()
        goal = obs["desired_goal"]
        goal_dim = goal.shape[0]
        state = obs["observation"]
        state_dim = state.shape[0]
        achieved_goal = obs["achieved_goal"]
        controller_goal_dim = obs["achieved_goal"].shape[0]
        action_dim = env.action_space.shape[0]
        env.seed(args.seed)
    else:
        obs, info = env.reset()
        state_dim = obs.shape[0]
        action_dim = env.action_space.shape[0]
        goal, next_goal = info['goal'], info['goal']
        goal_dim = goal.shape[0]
        state = obs
        achieved_goal = state[:goal_dim]
        controller_goal_dim = goal_dim
    coverage = 0
    entropy = 0
    mst_branch_score = 0
    entropy_start_flag = True
    
    if args.env_name in ["Reacher3D-v0"]:
        high = np.array([1., 1., 1.])
        low = -high
    elif args.env_name in ["Pusher-v0"]:
        high = np.array([2., 2., 2., 2., 2.])
        low = -high
    elif args.env_name in ["FetchPush-v1"]:
        high = np.array([0.8, 0.8, 0.8, 0.8, 0.8])
        low = -high
    elif args.env_name in ["FetchPickAndPlace-v1"]:
        high = np.array([0.8, 0.8, 0.8, 0.8, 0.8, 0.8])
        low = -high
    elif "AntMaze" in args.env_name:
        high = np.array([10., 10.])
        low = np.array([-2., -2.])
    elif ogbench_flag:
        u = env.unwrapped
        rows, cols = u.maze_map.shape[0], u.maze_map.shape[1]
        maze_unit = u._maze_unit
        offset_x, offset_y = u._offset_x, u._offset_y
        high = np.array([
            (cols - 1) * maze_unit - offset_x,
            (rows - 1) * maze_unit - offset_y
        ])
        low = np.array([
            -4 + maze_unit,
            -4 + maze_unit
        ])
    else:
        raise NotImplementedError
    
    man_scale = (high - low) / 2
    absolute_goal_scale = 0        
    
    tb_path = "{}/{}/{}/{}/{}".format(args.env_name, args.algo, args.reward_shaping, args.seed, args.sparse_rew_type)
    writer = SummaryWriter(log_dir=os.path.join(args.log_dir, tb_path))

    # Write Hyperparameters to file
    print("---------------------------------------")
    print("Current Arguments:")
    with open(os.path.join(args.log_dir, tb_path, "hps.txt"), 'w') as f:
        for arg in vars(args):
            print("{}: {}".format(arg, getattr(args, arg)))
            f.write("{}: {}\n".format(arg, getattr(args, arg)))
    print("---------------------------------------\n")

    if torch.cuda.is_available() and int(args.gid) > 0:
        torch.cuda.set_device(args.gid)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    file_name = f"{args.env_name}_{args.algo}_{args.reward_shaping}_{args.sparse_rew_type}_{args.seed}"
    output_data = {"frames": [], "reward": [], "dist": []}
    
    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False

    if args.env_name in ["Reacher3D-v0", "Pusher-v0", "FetchPickAndPlace-v1", "FetchPush-v1"]:
        calculate_controller_reward = utils.get_mbrl_fetch_reward_function(env, args.env_name,
                                                                           binary_reward=args.binary_int_reward,
                                                                           absolute_goal=args.absolute_goal)
    elif "Maze" in args.env_name or "maze" in args.env_name:
        calculate_controller_reward = utils.get_reward_function(env, args.env_name,
                                                                absolute_goal=args.absolute_goal,
                                                                binary_reward=args.binary_int_reward)
    else:
        raise NotImplementedError

    controller_buffer = utils.ReplayBuffer(maxsize=args.ctrl_buffer_size,
                                           reward_func=calculate_controller_reward,
                                           reward_scale=args.ctrl_rew_scale)
    manager_buffer = utils.ReplayBuffer(maxsize=args.man_buffer_size)

    # Forward Kinematic Model
    fkm_obj = FKMInterface(
        state_dim=state_dim,
        action_dim=action_dim,
        hidden_size=args.fkm_hidden_size,
        hidden_layer_num=args.fkm_hidden_layer_num,
        network_num=args.fkm_network_num,
        lr=args.fkm_lr,
    )
    fkm_obj_last_train_step = 0

    controller_policy = higl.Controller(
        state_dim=state_dim,
        goal_dim=controller_goal_dim,
        action_dim=action_dim,
        max_action=max_action,
        actor_lr=args.ctrl_act_lr,
        critic_lr=args.ctrl_crit_lr,
        no_xy=no_xy,
        absolute_goal=args.absolute_goal,
        policy_noise=train_ctrl_policy_noise,
        noise_clip=train_ctrl_noise_clip,
        man_policy_noise=train_man_policy_noise,
        man_policy_noise_clip=train_man_noise_clip,
    )

    manager_policy = higl.Manager(
        state_dim=state_dim,
        goal_dim=goal_dim,
        action_dim=controller_goal_dim,
        actor_lr=args.man_act_lr,
        critic_lr=args.man_crit_lr,
        candidate_goals=args.candidate_goals,
        correction=not args.no_correction,
        scale=man_scale,
        goal_loss_coeff=args.goal_loss_coeff,
        absolute_goal=args.absolute_goal,
        absolute_goal_scale=absolute_goal_scale,
        landmark_loss_coeff=args.landmark_loss_coeff,
        delta=args.delta,
        policy_noise=train_man_policy_noise,
        noise_clip=train_man_noise_clip,
        no_pseudo_landmark=args.no_pseudo_landmark,
        automatic_delta_pseudo=args.automatic_delta_pseudo,
        planner_start_step=args.planner_start_step,
        planner_cov_sampling=args.landmark_sampling,
        planner_clip_v=args.clip_v,
        n_landmark_cov=args.n_landmark_coverage,
        planner_initial_sample=args.initial_sample,
        planner_goal_thr=args.goal_thr,
        init_opc_delta=args.osp_delta,
        opc_delta_update_rate=args.osp_delta_update_rate,
        correction_type=args.correction_type,
    )

    if args.noise_type == "ou":
        man_noise = utils.OUNoise(goal_dim, sigma=args.man_noise_sigma)
        ctrl_noise = utils.OUNoise(action_dim, sigma=args.ctrl_noise_sigma)

    elif args.noise_type == "normal":
        man_noise = utils.NormalNoise(sigma=args.man_noise_sigma)
        ctrl_noise = utils.NormalNoise(sigma=args.ctrl_noise_sigma)

    if args.load_replay_buffer:
        manager_buffer.load("{}/{}_{}_{}_{}_manager_buffer.npz".format(args.save_dir, args.env_name, args.algo, args.sparse_rew_type, args.seed))
        controller_buffer.load("{}/{}_{}_{}_{}_controller_buffer.npz".format(args.save_dir, args.env_name, args.algo, args.sparse_rew_type, args.seed))

    # Initialize adjacency matrix and adjacency network
    n_states = 0
    state_list = []
    state_dict = {}
    adj_mat_size = 128
    adj_factor = args.adj_factor if args.algo in ['higl', 'aclg'] else 1
    adj_mat = np.diag(np.ones(adj_mat_size, dtype=np.uint8))
    traj_buffer = utils.TrajectoryBuffer(capacity=args.traj_buffer_size)
    if args.algo in ['higl', 'hrac', 'aclg']:
        a_net = ANet(controller_goal_dim, args.r_hidden_dim, args.r_embedding_dim)
        if args.load_adj_net:
            print("Loading adjacency network...")
            a_net.load_state_dict(torch.load("{}/{}_{}_{}_{}_a_network.pth".format(args.load_dir,
                                                                                args.env_name,
                                                                                args.algo,
                                                                                args.sparse_rew_type,
                                                                                args.seed)))
        a_net.to(device)
        optimizer_r = optim.Adam(a_net.parameters(), lr=args.lr_r)
    else:
        a_net = None

    if args.load:
        try:
            manager_policy.load(args.load_dir, args.env_name, args.load_algo, args.sparse_rew_type, args.seed)
            controller_policy.load(args.load_dir, args.env_name, args.load_algo, args.sparse_rew_type, args.seed)
            fkm_name = f"{args.env_name}_{args.load_algo}_{args.sparse_rew_type}_{args.seed}_EnsembleDynamicsModel.pth"
            if args.use_model_based_rollout and (Path(args.load_dir) / fkm_name).exists():
                fkm_obj.load(args.load_dir, args.env_name, args.load_algo, args.sparse_rew_type, args.seed)
            print("Loaded successfully.")
            just_loaded = True
        except Exception as e:
            just_loaded = False
            print(e, "Loading failed.")
    else:
        just_loaded = False

    # Logging Parameters
    total_timesteps = 0
    timesteps_since_eval = 0
    timesteps_since_manager = 0
    episode_timesteps = 0
    timesteps_since_subgoal = 0
    episode_num = 0
    done = True
    evaluations = []

    ep_obs_seq = None
    ep_ac_seq = None

    # Novelty PQ and novelty algorithm
    if args.algo in ['higl', 'aclg'] and args.use_novelty_landmark:
        if args.novelty_algo == 'rnd':
            novelty_pq = utils.PriorityQueue(args.n_landmark_novelty,
                                             close_thr=args.close_thr,
                                             discard_by_anet=args.discard_by_anet)
            rnd_input_dim = state_dim if not args.use_ag_as_input else controller_goal_dim
            RND = higl.RandomNetworkDistillation(rnd_input_dim, args.rnd_output_dim, args.rnd_lr, args.use_ag_as_input)
            print("Novelty PQ is generated")
        else:
            raise NotImplementedError
    else:
        novelty_pq = None
        RND = None

    ctrl_lossls = utils.LossesList()
    man_lossls = utils.LossesList()
    skip_ctrl_train = 0

    while total_timesteps < args.max_timesteps:
        args.save_dir = os.path.join(args.save_dir.split('steps')[0] if 'steps' in args.save_dir else args.save_dir, 'steps'
                                     , f'{total_timesteps//50000 * 50000}')
        if args.save_models and not os.path.exists(args.save_dir):
            os.makedirs(args.save_dir)
        if total_timesteps != 0 and not just_loaded and \
            args.step_update and total_timesteps % args.step_update_interval == 0 and len(controller_buffer) >= 5 * args.ctrl_batch_size:
            # Train controller
            use_mgp = args.ctrl_mgp_lambda > 0 and args.use_model_based_rollout and total_timesteps >= args.ctrl_gcmr_start_step
            use_osrp = args.ctrl_osrp_lambda > 0 and args.use_model_based_rollout and total_timesteps >= args.ctrl_gcmr_start_step
            ctrl_act_loss, ctrl_crit_loss = controller_policy.train(controller_buffer,
                                                                    args.step_update_interval,
                                                                    batch_size=args.ctrl_batch_size,
                                                                    discount=args.ctrl_discount,
                                                                    tau=args.ctrl_tau,
                                                                    fkm_obj=fkm_obj if (use_mgp or use_osrp) else None,
                                                                    mgp_lambda=args.ctrl_mgp_lambda if use_mgp else .0,
                                                                    osrp_lambda=args.ctrl_osrp_lambda if use_osrp else .0,
                                                                    manage_replay_buffer=manager_buffer if use_osrp else None,
                                                                    manage_actor=manager_policy.actor if use_osrp else None,
                                                                    manage_critic=manager_policy.critic if use_osrp else None,
                                                                    sg_scale=man_scale,
                                                                    )
            skip_ctrl_train += args.step_update_interval

            if episode_num % 10 == 0:
                print("Controller actor loss: {:.3f}".format(ctrl_act_loss['avg_act_loss']))
                print("Controller critic loss: {:.3f}".format(ctrl_crit_loss['avg_crit_loss']))


            # Train manager
            if skip_ctrl_train >= args.train_manager_freq and len(manager_buffer) >= 5 * args.man_batch_size:
                r_margin = (args.r_margin_pos + args.r_margin_neg) / 2
                man_act_loss, man_crit_loss, man_goal_loss, man_ld_loss, man_floss, avg_scaled_norm_direction = \
                    manager_policy.train(args.algo,
                                            controller_policy,
                                            manager_buffer,
                                            controller_buffer,
                                            ceil(skip_ctrl_train / args.train_manager_freq),
                                            batch_size=args.man_batch_size,
                                            discount=args.discount,
                                            tau=args.man_tau,
                                            a_net=a_net,
                                            r_margin=r_margin,
                                            novelty_pq=novelty_pq,
                                            total_timesteps=total_timesteps,
                                            fkm_obj=fkm_obj if args.use_model_based_rollout else None,
                                            exp_w=args.rollout_exp_w if 0 < args.rollout_exp_w < 1 else 1.,
                                            )
                skip_ctrl_train = 0

                if episode_num % 10 == 0:
                    print("Manager actor loss: {:.3f}".format(man_act_loss))
                    print("Manager critic loss: {:.3f}".format(man_crit_loss))
                    print("Manager goal loss: {:.3f}".format(man_goal_loss))
                    print("Manager landmark loss: {:.3f}".format(man_ld_loss))

        if done:
            # Update Novelty Priority Queue
            if ep_obs_seq is not None:
                assert ep_ac_seq is not None
                if args.algo in ['higl', 'aclg'] and args.use_novelty_landmark:
                    if args.novelty_algo == 'rnd':
                        if args.use_ag_as_input:
                            novelty = RND.get_novelty(np.array(ep_ac_seq).copy())
                        else:
                            novelty = RND.get_novelty(np.array(ep_obs_seq).copy())
                        novelty_pq.add_list(ep_obs_seq, ep_ac_seq, list(novelty), a_net=a_net)
                        novelty_pq.squeeze_by_kth(k=args.n_landmark_novelty)
                    else:
                        raise NotImplementedError

            if total_timesteps != 0 and not just_loaded:
                if episode_num % 10 == 0:
                    print("Episode {}".format(episode_num))

                if not args.step_update:
                    # Train controller
                    use_mgp = args.ctrl_mgp_lambda > 0 and args.use_model_based_rollout and total_timesteps >= args.ctrl_gcmr_start_step
                    use_osrp = args.ctrl_osrp_lambda > 0 and args.use_model_based_rollout and total_timesteps >= args.ctrl_gcmr_start_step
                    ctrl_act_loss, ctrl_crit_loss = controller_policy.train(controller_buffer,
                                                                            episode_timesteps,
                                                                            batch_size=args.ctrl_batch_size,
                                                                            discount=args.ctrl_discount,
                                                                            tau=args.ctrl_tau,
                                                                            fkm_obj=fkm_obj if (use_mgp or use_osrp) else None,
                                                                            mgp_lambda=args.ctrl_mgp_lambda if use_mgp else .0,
                                                                            osrp_lambda=args.ctrl_osrp_lambda if use_osrp else .0,
                                                                            manage_replay_buffer=manager_buffer if use_osrp else None,
                                                                            manage_actor=manager_policy.actor if use_osrp else None,
                                                                            manage_critic=manager_policy.critic if use_osrp else None,
                                                                            sg_scale=man_scale,
                                                                            )
                    # Train manager
                    if timesteps_since_manager >= args.train_manager_freq and len(manager_buffer) > 0:
                        timesteps_since_manager = 0
                        r_margin = (args.r_margin_pos + args.r_margin_neg) / 2
                        man_act_loss, man_crit_loss, man_goal_loss, man_ld_loss, man_floss, avg_scaled_norm_direction = \
                            manager_policy.train(args.algo,
                                                controller_policy,
                                                manager_buffer,
                                                controller_buffer,
                                                ceil(episode_timesteps/args.train_manager_freq),
                                                batch_size=args.man_batch_size,
                                                discount=args.discount,
                                                tau=args.man_tau,
                                                a_net=a_net,
                                                r_margin=r_margin,
                                                novelty_pq=novelty_pq,
                                                total_timesteps=total_timesteps,
                                                fkm_obj=fkm_obj if args.use_model_based_rollout else None,
                                                exp_w=args.rollout_exp_w if 0 < args.rollout_exp_w < 1 else 1.,
                                                )

                # Evaluate
                if timesteps_since_eval >= args.eval_freq:
                    timesteps_since_eval = 0
                    avg_ep_rew, avg_controller_rew, avg_steps, avg_env_finish, \
                    final_x, final_y, final_z, final_subgoal_x, final_subgoal_y, final_subgoal_z = \
                        evaluate_policy(env, args.env_name, manager_policy, controller_policy,
                                        calculate_controller_reward, args.ctrl_rew_scale,
                                        args.manager_propose_freq, len(evaluations), eval_episodes=args.eval_episode_num, goal_dim=goal_dim)

                    writer.add_scalar("eval/avg_ep_rew", avg_ep_rew, total_timesteps)
                    writer.add_scalar("eval/avg_controller_rew", avg_controller_rew, total_timesteps)
                    writer.add_scalar("eval/avg_steps_to_finish", avg_steps, total_timesteps)
                    writer.add_scalar("eval/perc_env_goal_achieved", avg_env_finish, total_timesteps)

                    evaluations.append([avg_ep_rew, avg_controller_rew, avg_steps])
                    output_data["frames"].append(total_timesteps)
                    if "Maze" in args.env_name or args.env_name in ["Reacher3D-v0", "Pusher-v0"]:
                        output_data["reward"].append(avg_env_finish)
                    else:
                        output_data["reward"].append(avg_ep_rew)
                    output_data["dist"].append(-avg_controller_rew)

                    if args.save_models:
                        controller_policy.save(args.save_dir, args.env_name, args.algo, args.sparse_rew_type, args.seed)
                        manager_policy.save(args.save_dir, args.env_name, args.algo, args.sparse_rew_type, args.seed)

                    elif args.save_replay_buffer:
                        manager_buffer.save("{}/{}_{}_{}_{}_manager_buffer".format(args.save_dir, args.env_name, args.algo, args.sparse_rew_type, args.seed))
                        controller_buffer.save("{}/{}_{}_{}_{}_controller_buffer".format(args.save_dir, args.env_name, args.algo, args.sparse_rew_type, args.seed))

                # Train adjacency network
                if args.algo in ["higl", "hrac", "aclg"]:
                    if traj_buffer.full():
                        for traj in traj_buffer.get_trajectory():
                            for i in range(len(traj)):
                                adj_factor = args.adj_factor if args.algo in ['higl', 'aclg'] else 1
                                for j in range(1, min(int(args.manager_propose_freq * adj_factor + 1), len(traj) - i)):
                                    q1 = tuple(np.round(traj[i]).astype(np.int32))
                                    q2 = tuple(np.round(traj[i + j]).astype(np.int32))
                                    if q1 not in state_dict:
                                        state_dict[q1] = n_states
                                        state_list.append(np.asarray(q1, dtype=np.float32))
                                        n_states += 1
                                    if q2 not in state_dict:
                                        state_dict[q2] = n_states
                                        state_list.append(np.asarray(q2, dtype=np.float32))
                                        n_states += 1
                                    if n_states > len(adj_mat):
                                        size = max(n_states, 2 * len(adj_mat))
                                        grown = np.eye(size, dtype=adj_mat.dtype)
                                        grown[:len(adj_mat), :len(adj_mat)] = adj_mat
                                        adj_mat = grown
                                    adj_mat[state_dict[q1], state_dict[q2]] = 1
                                    adj_mat[state_dict[q2], state_dict[q1]] = 1
                        if not args.load_adj_net:
                            print("Training adjacency network...")
                            utils.train_adj_net(a_net, state_list, adj_mat[:n_states, :n_states],
                                                optimizer_r, args.r_margin_pos, args.r_margin_neg,
                                                n_epochs=args.r_training_epochs, batch_size=args.r_batch_size,
                                                device=device, verbose=True)

                            if args.save_models:
                                if a_net != None:
                                    r_filename = os.path.join(args.save_dir,
                                                                  "{}_{}_{}_{}_a_network.pth".format(args.env_name,
                                                                                                     args.algo,
                                                                                                     args.sparse_rew_type,
                                                                                                     args.seed))
                                    torch.save(a_net.state_dict(), r_filename)
                                print("----- Adjacency network {} saved. -----".format(episode_num))

                        traj_buffer.reset()

                # Update Forward Kinematic Model
                enable_fkm = args.use_model_based_rollout and total_timesteps >= args.fkm_obj_start_step
                if fkm_obj is not None and enable_fkm and (total_timesteps - fkm_obj_last_train_step) >= args.train_fkm_freq:
                    if fkm_obj.trained:
                        fkm_val_loss = fkm_obj.eval(manager_buffer, args.fkm_batch_size)

                    fkm_loss = fkm_obj.train(manager_buffer, args.fkm_batch_size)

                    fkm_obj_last_train_step = total_timesteps

                    if args.save_models:
                        fkm_obj.save(args.save_dir, args.env_name, args.algo, args.sparse_rew_type, args.seed)

                # Update RND module
                if RND is not None:
                    rnd_loss = RND.train(controller_buffer, episode_timesteps, args.rnd_batch_size)
                    #writer.add_scalar("data/rnd_loss", rnd_loss, total_timesteps)

            # Reset environment
            if "Ant" in args.env_name or 'Fetch' in args.env_name  or 'Pusher' in args.env_name or 'Reacher' in args.env_name:
                obs = env.reset()
                goal = obs["desired_goal"]
                achieved_goal = obs["achieved_goal"]
                state = obs["observation"]
            else:
                obs, info = env.reset()
                achieved_goal = obs[:goal_dim]
                state = obs
                goal = info['goal']
            coverage = 0
            entropy = 0
            mst_branch_score = 0
            entropy_start_flag = True

            ep_obs_seq = [state]  # For Novelty PQ
            ep_ac_seq = [achieved_goal]
            traj_buffer.create_new_trajectory()
            traj_buffer.append(achieved_goal)
            
            achieved_goal_seq = [achieved_goal]

            done = False
            episode_reward = 0
            episode_timesteps = 0
            just_loaded = False
            episode_num += 1
            
            subgoal = manager_policy.sample_goal(state, goal)
            timesteps_since_subgoal = 0
            manager_transition = OrderedDict({
                'state': state,
                'next_state': None,
                'achieved_goal': achieved_goal,
                'next_achieved_goal': None,
                'goal': goal,
                'action': subgoal,
                'reward': 0,
                'done': False,
                'state_seq': [state],
                'actions_seq': [],
                'achieved_goal_seq': [achieved_goal],
                'seq_len': 0,
                'seq_mask': np.zeros(args.manager_propose_freq, dtype=np.float32),
            })
        action = controller_policy.select_action(state, subgoal)
        action = ctrl_noise.perturb_action(action, -max_action, max_action)
        action_copy = action.copy()
            
        if "Ant" in args.env_name or 'Fetch' in args.env_name  or 'Pusher' in args.env_name or 'Reacher' in args.env_name:
            next_tup, manager_reward, env_done, info = env.step(action_copy)
            next_goal = next_tup["desired_goal"]
            next_achieved_goal = next_tup['achieved_goal']
            next_state = next_tup["observation"]
            success = bool(info['is_success'])
            terminal = bool(env_done) and not bool(info.get('TimeLimit.truncated', False))
            done = bool(env_done)
        else:
            obs, manager_reward, terminal, truncated, info = env.step(action_copy)
            done = bool(terminal or truncated)
            success = bool(info.get("success", terminal))
            next_state = obs
            next_goal = goal
            next_achieved_goal = obs[:goal_dim]
            
        achieved_goal_seq.append(next_achieved_goal)
        
        # Update cumulative reward for the manager
        if args.reward_shaping == 'sparse':
            manager_transition['reward'] += float(success) * args.man_rew_scale
        else:
            manager_transition['reward'] += manager_reward * args.man_rew_scale

        traj_buffer.append(next_achieved_goal)
        ep_obs_seq.append(next_state)
        ep_ac_seq.append(next_achieved_goal)

        # Append low level sequence for off policy correction
        manager_transition['actions_seq'].append(action)
        manager_transition['state_seq'].append(next_state)
        manager_transition['achieved_goal_seq'].append(next_achieved_goal)

        controller_reward = calculate_controller_reward(achieved_goal, subgoal, next_achieved_goal,
                                                        args.ctrl_rew_scale, action)

        episode_reward += controller_reward

        # Store low level transition
        if args.inner_dones:
            ctrl_done = terminal or (timesteps_since_subgoal + 1) % args.manager_propose_freq == 0
        else:
            ctrl_done = terminal

        controller_transition = OrderedDict({
            'state': state,
            'next_state': next_state,
            'achieved_goal': achieved_goal,
            'next_achieved_goal': next_achieved_goal,
            'goal': subgoal,
            'action': action,
            'reward': controller_reward,
            'done': float(ctrl_done),
            'state_seq': [],
            'actions_seq': [],
            'achieved_goal_seq': [],
            'seq_len': 0,
            'seq_mask': np.zeros(0, dtype=np.float32)
        })
        controller_buffer.add(controller_transition)

        subgoal = controller_policy.subgoal_transition(achieved_goal, subgoal, next_achieved_goal)
        state = next_state
        goal = next_goal
        achieved_goal = next_achieved_goal

        episode_timesteps += 1
        total_timesteps += 1
        timesteps_since_eval += 1
        timesteps_since_manager += 1
        timesteps_since_subgoal += 1

        if done or total_timesteps >= args.max_timesteps or timesteps_since_subgoal == args.manager_propose_freq:
            manager_transition = finalize_manager_transition(
                manager_transition,
                next_state=state,
                next_achieved_goal=achieved_goal,
                done_flag=terminal,
                c=args.manager_propose_freq,
                action_dim=action_dim
            )
            if args.sparse_rew_type == 's2rs':
                new_entropy = knn_entropy(achieved_goal_seq)
                new_coverage = compute_coverage(achieved_goal_seq)
                new_mst_branch_score = compute_mst_branch_score(achieved_goal_seq, jitter_rho=args.mst_jitter_rho)
                if entropy_start_flag:
                    entropy = new_entropy
                    entropy_start_flag = False
                cov_diff = new_coverage - coverage
                ent_diff = new_entropy - entropy
                mst_branch_diff = new_mst_branch_score - mst_branch_score
                cov_term = args.con_rew_scale * cov_diff + args.ent_rew_scale * ent_diff + args.mst_rew_scale * mst_branch_diff
                manager_transition['reward'] += args.man_rew_scale * args.cov_term_scale * cov_term
                coverage = new_coverage
                entropy = new_entropy
                mst_branch_score = new_mst_branch_score
                writer.add_scalar("data/coverage", coverage, total_timesteps)
                writer.add_scalar("data/cov_diff", cov_diff, total_timesteps)
                writer.add_scalar("data/entropy", entropy, total_timesteps)
                writer.add_scalar("data/ent_diff", ent_diff, total_timesteps)
                writer.add_scalar("data/mst_branch", new_mst_branch_score, total_timesteps)
                writer.add_scalar("data/mst_branch_diff", mst_branch_diff, total_timesteps)
            writer.add_scalar("data/manager_ep_rew", manager_transition['reward'], total_timesteps)
            writer.add_scalar("data/seq_len", manager_transition['seq_len'], total_timesteps)
            manager_buffer.add(manager_transition)
            if done or total_timesteps >= args.max_timesteps:
                continue

            subgoal = manager_policy.sample_goal(state, goal)

            if not args.absolute_goal:
                subgoal = man_noise.perturb_action(subgoal, min_action=-man_scale, max_action=man_scale)
            else:
                subgoal = man_noise.perturb_action(subgoal, min_action=-man_scale, max_action=man_scale)

            # Reset number of timesteps since we sampled a subgoal
            timesteps_since_subgoal = 0

            # Create a high level transition
            manager_transition = OrderedDict({
                'state': state,
                'next_state': None,
                'achieved_goal': achieved_goal,
                'next_achieved_goal': None,
                'goal': goal,
                'action': subgoal,
                'reward': 0,
                'done': False,
                'state_seq': [state],
                'actions_seq': [],
                'achieved_goal_seq': [achieved_goal],
                'seq_len': 0,
                'seq_mask': np.zeros(args.manager_propose_freq, dtype=np.float32)
            })

    # Final evaluation
    avg_ep_rew, avg_controller_rew, avg_steps, avg_env_finish, \
    final_x, final_y, final_z, final_subgoal_x, final_subgoal_y, final_subgoal_z = \
        evaluate_policy(env, args.env_name, manager_policy, controller_policy, calculate_controller_reward,
                        args.ctrl_rew_scale, args.manager_propose_freq, len(evaluations), eval_episodes=args.eval_episode_num, goal_dim=goal_dim)

    writer.add_scalar("eval/avg_ep_rew", avg_ep_rew, total_timesteps)
    writer.add_scalar("eval/avg_controller_rew", avg_controller_rew, total_timesteps)
    writer.add_scalar("eval/avg_steps_to_finish", avg_steps, total_timesteps)
    writer.add_scalar("eval/perc_env_goal_achieved", avg_env_finish, total_timesteps)

    print(args.env_name)
    if "Maze" in args.env_name or "AntPush" in args.env_name \
        or args.env_name in ["Reacher3D-v0", "Pusher-v0", "FetchPickAndPlace-v1", "FetchPush-v1", 'HandManipulatePen-v0', 'antmaze-medium-navigate-v0', "pointmaze-large-navigate-v0", "PandaPush-v3", 'pointmaze-teleport-navigate-v0']:
        writer.add_scalar("eval/avg_steps_to_finish", avg_steps, total_timesteps)
        writer.add_scalar("eval/perc_env_goal_achieved", avg_env_finish, total_timesteps)

    evaluations.append([avg_ep_rew, avg_controller_rew, avg_steps])
    output_data["frames"].append(total_timesteps)
    if "Maze" in args.env_name or args.env_name in ["Reacher3D-v0", "Pusher-v0"]:
        output_data["reward"].append(avg_env_finish)
    else:
        output_data["reward"].append(avg_ep_rew)
    output_data["dist"].append(-avg_controller_rew)

    args.save_dir = os.path.join(args.save_dir.split('steps')[0] if 'steps' in args.save_dir else args.save_dir, 'steps'
                                         , f'{total_timesteps//50000 * 50000}')
    if args.save_models:
        if not os.path.exists(args.save_dir):
            os.makedirs(args.save_dir)
        controller_policy.save(args.save_dir, args.env_name, args.algo, args.sparse_rew_type, args.seed)
        manager_policy.save(args.save_dir, args.env_name, args.algo, args.sparse_rew_type, args.seed)

        if args.use_model_based_rollout and fkm_obj.trained:
            fkm_obj.save(args.save_dir, args.env_name, args.algo, args.sparse_rew_type, args.seed)

    output_df = pd.DataFrame(output_data).drop_duplicates(subset="frames", keep="last")
    output_df.to_csv(os.path.join("./results", file_name+".csv"), float_format="%.4f", index=False)
    print("Training finished.")

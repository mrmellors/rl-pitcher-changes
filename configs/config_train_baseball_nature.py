import os

class config:
    # env knobs (so you don't hardcode them in the launcher)
    max_inning_runs = 10

    # required by the framework
    output_path = "results/baseball_nature/run_2/"
    log_path = os.path.join(output_path, "train.log")
    model_output = os.path.join(output_path, "model.pt")

    os.makedirs(output_path, exist_ok=True)

    num_runs = 1
    seed = 0

    # training horizon
    nsteps_train = 1_000_000    # 1_000_000, 100_000
    learning_start = 10_000     # 10_000 , 2_000

    # replay / updates
    buffer_size = 200_000       # 200_000, 50_000
    batch_size = 32
    gamma = 0.99
    learning_freq = 1
    target_update_freq = 1_000


    # logging / saving / eval
    log_freq = 1_000
    saving_freq = 10_000
    eval_freq = 10_000
    num_episodes_test = 100

    # exploration
    eps_begin = 1.0
    eps_end = 0.05
    eps_nsteps = 200_000        # 200_000, 30_000

    # LR schedule (REQUIRED by your train script pattern)
    lr_begin = 1e-3
    lr_end = 5e-4
    lr_nsteps = 200_000         # 200_000, 30_000

    # framework flags
    render_train = False
    render_test = False
    record = False
    soft_epsilon = 0.01
    state_history = 1

    # gradient clipping (your DQN code uses these)
    grad_clip = True
    clip_val = 1.0

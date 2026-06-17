import os

class config:
    num_runs = 1
    seed = 0

    nsteps_train = 1_000_000       # 1_000_000, 100_000
    learning_starts = 10_000       # 10_000 , 2_000
    replay_buffer_size = 200_000   # 200_000, 50_000
    buffer_size = replay_buffer_size

    num_episodes_test = 100

    learning_start = learning_starts

    # Exploration
    eps_begin = 1.0
    eps_end = 0.05
    eps_nsteps = 200_000          # 200_000, 30_000

    # Learning rate schedule (REQUIRED by train_baseball_linear.py)
    lr_begin = 1e-3
    lr_end = 5e-4
    lr_nsteps = 200_000         # 200_000, 30_000

    # DQN core
    batch_size = 32
    gamma = 0.99
    learning_freq = 1
    target_update_freq = 1_000

    # Logging / eval / saving
    eval_freq = 10_000
    saving_freq = 10_000
    log_freq = 1_000

    state_history = 1


    render = False             # some code checks this
    render_train = False
    render_test = False
    render_freq = 0

    record = False             # some code checks this
    record_path = "results/baseball_linear/run_1/recordings/"

    soft_epsilon = 0.0         # if code uses a minimum eps in get_action()

    clip_val = 1.0             # if code clips rewards / Q targets
    grad_clip = 10.0           # if optimizer step clips grads

    log_path = os.path.join("results", "baseball_linear", "run_1", "train.log")


    output_path = "results/baseball_linear/run_1/"
    model_output = "results/baseball_linear/run_1/model.pt"
    log_path = os.path.join("results", "baseball_linear", "run_1", "train.log")

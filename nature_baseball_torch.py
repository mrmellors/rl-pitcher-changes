import torch
import torch.nn as nn

from q5_nature_torch import NatureQN

class NatureBaseballQN(NatureQN):
    """
    Same API as NatureQN, but works with 1x1 "images" like your baseball state (1,1,7).
    We use 1x1 convs instead of 3x3.
    """

    def initialize_models(self):
        state_shape = self.env.state_shape()
        img_height, img_width, n_channels = state_shape
        num_actions = self.env.num_actions()

        in_ch = n_channels * self.config.state_history

        # 1x1 conv stack (valid for H=W=1)
        conv = nn.Sequential(
            nn.Conv2d(in_ch, 32, kernel_size=1, stride=1),
            nn.ReLU(),
            nn.Conv2d(32, 64, kernel_size=1, stride=1),
            nn.ReLU(),
            nn.Flatten(),
        )

        with torch.no_grad():
            sample = torch.zeros(1, in_ch, img_height, img_width)
            conv_out_size = conv(sample).shape[1]

        self.q_network = nn.Sequential(
            nn.Conv2d(in_ch, 32, kernel_size=1, stride=1),
            nn.ReLU(),
            nn.Conv2d(32, 64, kernel_size=1, stride=1),
            nn.ReLU(),
            nn.Flatten(),
            nn.Linear(conv_out_size, 128),
            nn.ReLU(),
            nn.Linear(128, num_actions),
        )

        self.target_network = nn.Sequential(
            nn.Conv2d(in_ch, 32, kernel_size=1, stride=1),
            nn.ReLU(),
            nn.Conv2d(32, 64, kernel_size=1, stride=1),
            nn.ReLU(),
            nn.Flatten(),
            nn.Linear(conv_out_size, 128),
            nn.ReLU(),
            nn.Linear(128, num_actions),
        )

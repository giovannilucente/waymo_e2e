import torch
import torch.nn as nn


class TrajectoryRegressor(nn.Module):
    """Directly regress a future trajectory from camera images and driving intent."""

    def __init__(self, input_len=20, num_cameras=8, hidden_dim=128):
        super().__init__()
        self.num_cameras = num_cameras
        self.intent_to_id = {
            "GO_STRAIGHT": 0,
            "GO_LEFT": 1,
            "GO_RIGHT": 2,
        }

        self.image_encoder = nn.Sequential(
            nn.Conv2d(3, 32, kernel_size=5, stride=2, padding=2),
            nn.ReLU(inplace=True),
            nn.Conv2d(32, 64, kernel_size=3, stride=2, padding=1),
            nn.ReLU(inplace=True),
            nn.Conv2d(64, 128, kernel_size=3, stride=2, padding=1),
            nn.ReLU(inplace=True),
            nn.AdaptiveAvgPool2d(1),
            nn.Flatten(),
        )
        self.intent_embedding = nn.Embedding(len(self.intent_to_id), 16)
        self.trajectory_head = nn.Sequential(
            nn.Linear(num_cameras * 128 + 16, hidden_dim),
            nn.ReLU(inplace=True),
            nn.Linear(hidden_dim, input_len * 2),
        )
        self.input_len = input_len

    def forward(self, images, intent):
        batch_size, num_cameras, channels, height, width = images.shape
        if num_cameras != self.num_cameras:
            raise ValueError(
                f"Expected {self.num_cameras} camera images, got {num_cameras}"
            )

        camera_features = self.image_encoder(
            images.reshape(batch_size * num_cameras, channels, height, width)
        )
        camera_features = camera_features.reshape(batch_size, -1)

        try:
            intent_ids = torch.tensor(
                [self.intent_to_id[value] for value in intent],
                dtype=torch.long,
                device=images.device,
            )
        except KeyError as error:
            raise ValueError(f"Unsupported driving intent: {error.args[0]}") from error

        intent_features = self.intent_embedding(intent_ids)
        features = torch.cat((camera_features, intent_features), dim=1)
        trajectory = self.trajectory_head(features)
        return trajectory.reshape(batch_size, self.input_len, 2)

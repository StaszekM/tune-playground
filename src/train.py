import os
import tempfile

import mlflow
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.optim as optim
from ray import tune
from ray.air.integrations.mlflow import setup_mlflow
from ray.tune import Checkpoint, RunConfig
from ray.tune.schedulers import ASHAScheduler
from torch.utils.data import DataLoader
from torchvision import datasets, transforms


class ConvNet(nn.Module):
    def __init__(self):
        super(ConvNet, self).__init__()
        # In this example, we don't change the model architecture
        # due to simplicity.
        self.conv1 = nn.Conv2d(1, 3, kernel_size=3)
        self.fc = nn.Linear(192, 10)

    def forward(self, x):
        x = F.relu(F.max_pool2d(self.conv1(x), 3))
        x = x.view(-1, 192)
        x = self.fc(x)
        return F.log_softmax(x, dim=1)


def train_func(model, optimizer: optim.SGD, train_loader):
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model.train()
    losses = []
    for batch_idx, (data, target) in enumerate(train_loader):
        data, target = data.to(device), target.to(device)
        optimizer.zero_grad()
        output = model(data)
        loss = F.nll_loss(output, target)
        loss.backward()
        optimizer.step()
        losses.append(loss.item())
    return torch.mean(torch.tensor(losses)).item()


def test_func(model, data_loader):
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model.eval()
    correct = 0
    total = 0
    with torch.no_grad():
        for batch_idx, (data, target) in enumerate(data_loader):
            data, target = data.to(device), target.to(device)
            outputs = model(data)
            _, predicted = torch.max(outputs.data, 1)
            total += target.size(0)
            correct += (predicted == target).sum().item()

    return correct / total


PROJECT_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..")) + os.sep

mlflow_tracking_uri = f"sqlite:///{PROJECT_ROOT}mlflow.db"
experiment_name = "setup_mlflow_example_v2"


NUM_STEPS = 10


def train_mnist(config):
    ctx = tune.get_context()
    trial_mlflow = setup_mlflow(
        config,
        experiment_name=experiment_name,
        tracking_uri=mlflow_tracking_uri,
        run_name=ctx.get_trial_id(),
    )

    # Data Setup
    mnist_transforms = transforms.Compose(
        [transforms.ToTensor(), transforms.Normalize((0.1307,), (0.3081,))]
    )

    train_loader = DataLoader(
        datasets.MNIST("~/data", train=True, download=True, transform=mnist_transforms),
        batch_size=64,
        shuffle=True,
    )
    test_loader = DataLoader(
        datasets.MNIST("~/data", train=False, transform=mnist_transforms),
        batch_size=64,
        shuffle=True,
    )

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    model = ConvNet()
    model.to(device)

    optimizer = optim.SGD(
        model.parameters(), lr=config["lr"], momentum=config["momentum"]
    )
    for i in range(NUM_STEPS):
        mean_loss = train_func(model, optimizer, train_loader)
        acc = test_func(model, test_loader)

        tmp_dir = tempfile.TemporaryDirectory(delete=False)

        with tmp_dir as temp_checkpoint_dir:
            checkpoint = None
            if (i + 1) % 5 == 0:
                # This saves the model to the trial directory
                torch.save(
                    model.state_dict(), os.path.join(temp_checkpoint_dir, "model.pth")
                )
                checkpoint = Checkpoint.from_directory(temp_checkpoint_dir)

        trial_mlflow.log_metrics(
            {"mean_accuracy": acc, "mean_loss": mean_loss, "iterations": i}, step=i
        )
        # Send the current training result back to Tune
        tune.report(
            {"mean_accuracy": acc, "mean_loss": mean_loss, "iterations": i},
            checkpoint=checkpoint,
        )

        tmp_dir.cleanup()


# Download the dataset first
datasets.MNIST(f"{PROJECT_ROOT}data", train=True, download=True)


mlflow.set_tracking_uri(mlflow_tracking_uri)
mlflow.set_experiment(experiment_name=experiment_name)

search_space = {
    "lr": tune.sample_from(lambda _: 10 ** (-10 * np.random.rand())),
    "momentum": tune.uniform(0.1, 0.9),
    "steps": NUM_STEPS,
    "tracking_uri": mlflow.get_tracking_uri(),
}

tuner = tune.Tuner(
    train_mnist,
    tune_config=tune.TuneConfig(
        num_samples=10,
        scheduler=ASHAScheduler(metric="mean_accuracy", mode="max"),
    ),
    run_config=RunConfig(
        name="test_experiment",
    ),
    param_space=search_space,
)
tuner.fit()

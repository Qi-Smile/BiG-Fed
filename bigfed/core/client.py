"""Federated learning client implementation."""

import copy
from typing import Optional, Tuple
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader


class Client:
    """
    Federated learning client.

    Each client maintains local data and can perform local training,
    upload models to servers, and validate received models.
    """

    def __init__(
        self,
        client_id: int,
        train_loader: DataLoader,
        test_loader: DataLoader,
        model_template: nn.Module,
        config: dict,
        device: torch.device,
        is_byzantine: bool = False
    ):
        """
        Initialize client.

        Args:
            client_id: Unique client identifier
            train_loader: DataLoader for local training data
            test_loader: DataLoader for local test data
            model_template: Template model (will be deep copied)
            config: Configuration dictionary
            device: PyTorch device (CPU/CUDA)
            is_byzantine: Whether this is a Byzantine (malicious) client
        """
        self.client_id = client_id
        self.train_loader = train_loader
        self.test_loader = test_loader
        self.device = device
        self.is_byzantine = is_byzantine

        # Create local model (deep copy of template)
        self.model = copy.deepcopy(model_template).to(device)

        # Training configuration
        self.local_epochs = config.fl.local_epochs
        self.lr = config.fl.learning_rate
        self.momentum = config.fl.momentum
        self.optimizer_name = config.fl.optimizer

        # Attack and validation
        self.attack = None
        self.validator = None

        # Model to upload (set after local training)
        self._upload_model = None

    def set_attack(self, attack):
        """
        Set attack method for Byzantine client.

        Args:
            attack: Attack object with attack() method
        """
        self.attack = attack

    def set_validator(self, validator):
        """
        Set validator for model validation.

        Args:
            validator: Validator object with validate() method
        """
        self.validator = validator

    def local_train(self, global_model: nn.Module) -> nn.Module:
        """
        Perform local training starting from global model.

        Args:
            global_model: Global model from server

        Returns:
            Locally trained model
        """
        # Deep copy global model as starting point
        self.model = copy.deepcopy(global_model).to(self.device)
        self.model.train()

        # Setup optimizer
        if self.optimizer_name == 'sgd':
            optimizer = optim.SGD(
                self.model.parameters(),
                lr=self.lr,
                momentum=self.momentum
            )
        elif self.optimizer_name == 'adam':
            optimizer = optim.Adam(self.model.parameters(), lr=self.lr)
        else:
            raise ValueError(f"Unknown optimizer: {self.optimizer_name}")

        # Loss function
        criterion = nn.CrossEntropyLoss()

        # Train for local epochs
        for epoch in range(self.local_epochs):
            for batch_idx, (data, target) in enumerate(self.train_loader):
                data, target = data.to(self.device), target.to(self.device)

                optimizer.zero_grad()
                output = self.model(data)
                loss = criterion(output, target)
                loss.backward()
                optimizer.step()

        return self.model

    def upload(self) -> dict:
        """
        Upload model to server.

        If client is Byzantine and has an attack, the model may be modified.

        Returns:
            Model state_dict to upload (possibly attacked)
        """
        model_dict = self.model.state_dict()

        # Apply attack if Byzantine
        if self.is_byzantine and self.attack is not None:
            model_dict = self.attack.attack(model_dict, client_id=self.client_id)

        return model_dict

    def receive(self, model_dict: dict) -> None:
        """
        Receive model from server.

        Args:
            model_dict: Model state_dict broadcasted by server
        """
        self._received_model_dict = dict(model_dict)

    def validate(self, round_num: int, total_rounds: int, **context) -> Tuple[bool, dict]:
        """
        Validate received model and decide whether to accept it.

        Args:
            round_num: Current training round
            total_rounds: Total number of training rounds
            **context: Additional context (e.g., all_server_dicts for Fed-MS)

        Returns:
            Tuple of (accept, final_dict)
        """
        if self.validator is None:
            # No validator, accept received model by default
            self.model.load_state_dict(self._received_model_dict)
            return True, self._received_model_dict

        # Use validator to check
        accept, final_dict = self.validator.validate(
            received_dict=self._received_model_dict,
            local_dict=self.model.state_dict(),
            round_num=round_num,
            total_rounds=total_rounds,
            **context
        )

        # Update local model based on validation result
        if accept:
            self.model.load_state_dict(final_dict)

        return accept, final_dict

    def evaluate(self, model: Optional[nn.Module] = None) -> Tuple[float, float]:
        """
        Evaluate model on local test data.

        Args:
            model: Model to evaluate (if None, use self.model)

        Returns:
            Tuple of (test_loss, test_accuracy)
        """
        if model is None:
            model = self.model

        model = model.to(self.device)
        model.eval()

        criterion = nn.CrossEntropyLoss()
        test_loss = 0.0
        correct = 0
        total = 0

        with torch.no_grad():
            for data, target in self.test_loader:
                data, target = data.to(self.device), target.to(self.device)
                output = model(data)
                loss = criterion(output, target)

                test_loss += loss.item() * data.size(0)
                pred = output.argmax(dim=1, keepdim=True)
                correct += pred.eq(target.view_as(pred)).sum().item()
                total += data.size(0)

        test_loss /= total
        test_accuracy = 100.0 * correct / total

        return test_loss, test_accuracy

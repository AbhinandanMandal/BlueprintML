
import torch
import torch.nn as nn
import torch.nn.functional as F
import matplotlib.pyplot as plt
from torch.utils.data import DataLoader
from torchvision import datasets, transforms
from CBM.Model import ConceptBottleneckModel

# The work has been done on kaggle. Change directory accordingly
train_dir = "/kaggle/input/datasets/ayush1220/cifar10/cifar10/train"
test_dir = "/kaggle/input/datasets/ayush1220/cifar10/cifar10/test"

"""
The following is the implementation of CONCEPT BOTTLENECK MODEL (https://proceedings.mlr.press/v119/koh20a/koh20a.pdf)
Concept bottleneck model is works in human intuition way. Where we first train
model to learn concepts from training input and from from concepts 
model finally able to learn predictions. 
"""

"""
According to the literature https://proceedings.mlr.press/v119/koh20a/koh20a.pdf
We need to have three things in input (x, c, y).
x = input, c = concepts, y = targets
"""

"""
In CIFAR-10 dataset, we've images of
BIRD, AIRPLANE, DOG, SHIP, FROG, HORSE, AUTOMOBILE, DEER, TRUCK, CAT
"""
# Input we have, now defining concepts and targets
# we need to define concepts based on these a model can learn about what should be output.
CONCEPTS = [
    "has_wings",
    "has_wheels",
    "is_animal",
    "in_water",
    "in_sky",
    "has_four_legs",
    "has_fur",
    "is_vehicle",
]

CIFAR10_CLASSES = [
    "airplane", "automobile", "bird", "cat", "deer",
    "dog", "frog", "horse", "ship", "truck"]

# According to the theory, the concept would be a matrix
# We've defined concept of length 8 and we've total 10 classes
# Then concept matrix would be 10x8
CLASS_CONCEPT_MATRIX = torch.tensor([
    [1, 1, 0, 0, 1, 0, 0, 1],  # airplane
    [0, 1, 0, 0, 0, 0, 0, 1],  # automobile
    [1, 0, 1, 0, 1, 0, 0, 0],  # bird
    [0, 0, 1, 0, 0, 1, 1, 0],  # cat
    [0, 0, 1, 0, 0, 1, 1, 0],  # deer
    [0, 0, 1, 0, 0, 1, 1, 0],  # dog
    [0, 0, 1, 1, 0, 1, 0, 0],  # frog
    [0, 0, 1, 0, 0, 1, 1, 0],  # horse
    [0, 0, 0, 1, 0, 0, 0, 1],  # ship
    [0, 1, 0, 0, 0, 0, 0, 1],  # truck
], dtype=torch.float32)

"""
Why [1, 1, 0, 0, 1, 0, 0, 1],  # airplane?
Generally, how we humans define an airplane? 
It should be have wings, wheels, fly in the sky, and it's a vehicle.
So, here has_wings = 1, has_wheels = 1, in_sky = 1, is_vehicle=1
so, concept matrix for airplane = [1, 1, 0, 0, 1, 0, 0, 1]

Similarly, done for others to.
"""


# Loading the training CBM
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print(device, flush=True)
concept_matrix = CLASS_CONCEPT_MATRIX.to(device)

# Transformation for training and testing data
train_transform = transforms.Compose([
    transforms.RandomHorizontalFlip(),
    transforms.ToTensor(),
    transforms.Normalize((0.4914, 0.4822, 0.4465), (0.2470, 0.2435, 0.2616)),
])

test_transform = transforms.Compose([
    transforms.ToTensor(),
    transforms.Normalize((0.4914, 0.4822, 0.4465), (0.2470, 0.2435, 0.2616)),
])




# Train, Test dataset directory already mentioned
train_ds = datasets.ImageFolder(train_dir, transform=train_transform)
test_ds = datasets.ImageFolder(test_dir, transform=test_transform)
print(
    f"Loaded train={len(train_ds)}, test={len(test_ds)}, classes={train_ds.classes}", flush=True)
train_loader = DataLoader(train_ds, batch_size=128, shuffle=True,
                          num_workers=0, pin_memory=(device.type == "cuda"))
test_loader = DataLoader(test_ds, batch_size=256, shuffle=False,
                         num_workers=0, pin_memory=(device.type == "cuda"))

model = ConceptBottleneckModel(
    num_concepts=len(CONCEPTS), num_classes=10).to(device)
optimizer = torch.optim.AdamW(model.parameters(), lr=1e-3, weight_decay=1e-4)
lambda_c, bs = 1.0, 128

"""
what is lambda_c = 1.0?
According to the literature https://proceedings.mlr.press/v119/koh20a/koh20a.pdf
There are, 3 ways in which, we can train Concept Bottleneck Models. 
These are, Independent way, Sequential way, Joint way.

Here, we'll follow Joint way to train the model, where 
task_objective + lambda_c * concept_objective
"""

for epoch in range(20):
    model.train()
    total_loss, total_task, total_concept = 0.0, 0.0, 0.0
    for step, (images, labels) in enumerate(train_loader):
        images, labels = images.to(device, non_blocking=True), labels.to(
            device, non_blocking=True)
        # Needed for joint training objective
        weak_concepts = concept_matrix[labels]

        optimizer.zero_grad()
        class_logits, concept_logits, _ = model(images)

        loss_task = F.cross_entropy(class_logits, labels)  # From literature
        loss_concept = F.binary_cross_entropy_with_logits(
            concept_logits, weak_concepts)  # From literature
        loss = loss_task + lambda_c * loss_concept  # Overall loss objective

        loss.backward()
        optimizer.step()

        total_loss += loss.item() * images.size(0)
        total_task += loss_task.item() * images.size(0)
        total_concept += loss_concept.item() * images.size(0)

        if step == 0 and epoch == 0:
            print("First batch completed successfully.", flush=True)

    n = len(train_ds)
    print(
        f"Epoch {epoch+1:2d} | Loss: {total_loss/n:.4f} | "
        f"Task: {total_task/n:.4f} | Concept: {total_concept/n:.4f}",
        flush=True,)

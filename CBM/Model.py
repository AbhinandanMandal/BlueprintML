
import torch
import torch.nn as nn 
"""
Here, we'll build Concept Bottleneck Model for training purpose.
According to the literature, Concept Bottleneck Model should consist of
a feature extractor, concept head (map input to concept) and task head (map concept to output)
Concept Bottleneck Model: https://proceedings.mlr.press/v119/koh20a/koh20a.pdf
"""


class ConceptBottleneckModel(nn.Module):
    def __init__(self, num_concepts: int = 8, num_classes: int = 10):
        super().__init__()
        # The overall backbone conditioned is dependent on us, we can use/create whatever we want
        self.backbone = nn.Sequential(
            nn.Conv2d(3, 64, kernel_size=3, padding=1),
            nn.BatchNorm2d(64),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(2),  # 16x16

            nn.Conv2d(64, 128, kernel_size=3, padding=1),
            nn.BatchNorm2d(128),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(2),  # 8x8

            nn.Conv2d(128, 256, kernel_size=3, padding=1),
            nn.BatchNorm2d(256),
            nn.ReLU(inplace=True),
            nn.AdaptiveAvgPool2d((1, 1)),
            nn.Flatten(),
        )
        self.concept_head = nn.Linear(256, num_concepts)
        self.task_head = nn.Linear(num_concepts, num_classes)

    def forward(self, x: torch.Tensor, intervene_concepts: torch.Tensor | None = None):
        # Using intervene concept, a human can help model to introspect and learn better
        feats = self.backbone(x)
        concept_logits = self.concept_head(feats)
        concept_probs = torch.sigmoid(concept_logits)

        bottleneck = intervene_concepts if intervene_concepts is not None else concept_probs
        class_logits = self.task_head(bottleneck)
        return class_logits, concept_logits, concept_probs

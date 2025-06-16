import torch.nn as nn


class MLPClassifier(nn.Module):
    def __init__(self, embedding_dim, hidden_size,
                 use_batchnorm, dropout_ratio, num_classes):
        super(MLPClassifier, self).__init__()

        modules = []

        in_features = embedding_dim
        for out_features in hidden_size:
            # Linear layer
            modules.append(
                nn.Linear(in_features, out_features, bias=True)
            )

            # batchnorm layer
            if use_batchnorm:
                modules.append(nn.BatchNorm1d(out_features))

            # dropout layer
            if dropout_ratio > 0.0:
                modules.append(nn.Dropout(p=dropout_ratio))

            # activation
            modules.append(nn.ReLU())

            in_features = out_features
        
        # last layer
        modules.append(nn.Linear(in_features, num_classes, bias=True))

        self.mlp = nn.Sequential(*modules)

    def forward(self, x):
        return self.mlp(x)
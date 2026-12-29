from nanoriver.linear import Linear
from nanoriver.activations import relu


class MLP:

    def __init__(
        self,
        input_dim,
        hidden_dim,
        output_dim
    ):
        self.linear1 = Linear(
            input_dim,
            hidden_dim,
            seed=42
        )

        self.linear2 = Linear(
            hidden_dim,
            output_dim,
            seed=43
        )

    def forward(self, x):
        hidden = self.linear1.forward(x)

        activated = relu(hidden)

        output = self.linear2.forward(
            activated
        )

        return output

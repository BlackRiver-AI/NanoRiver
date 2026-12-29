import numpy as np


def unbroadcast(grad, shape):

    while grad.ndim > len(shape):

        grad = grad.sum(axis=0)

    for axis, size in enumerate(shape):

        if size == 1:

            grad = grad.sum(
                axis=axis,
                keepdims=True
            )

    return grad.reshape(shape)


class Tensor:

    def __init__(
        self,
        data,
        parents=(),
        op=""
    ):

        self.data = np.array(
            data,
            dtype=np.float32
        )

        self.grad = np.zeros_like(
            self.data
        )

        self._parents = tuple(parents)

        self._op = op

        self._backward = lambda: None

    def __repr__(self):

        return (
            f"Tensor(data={self.data}, "
            f"grad={self.grad}, "
            f"op='{self._op}')"
        )

    def __add__(self, other):

        if not isinstance(other, Tensor):
            other = Tensor(other)

        out = Tensor(
            self.data + other.data,
            parents=(self, other),
            op="+"
        )

        def _backward():

            self.grad += unbroadcast(
                out.grad,
                self.data.shape
            )

            other.grad += unbroadcast(
                out.grad,
                other.data.shape
            )

        out._backward = _backward

        return out

    def __mul__(self, other):

        if not isinstance(other, Tensor):
            other = Tensor(other)

        out = Tensor(
            self.data * other.data,
            parents=(self, other),
            op="*"
        )

        def _backward():

            self.grad += unbroadcast(
                other.data * out.grad,
                self.data.shape
            )

            other.grad += unbroadcast(
                self.data * out.grad,
                other.data.shape
            )

        out._backward = _backward

        return out

    def __pow__(self, exponent):

        out = Tensor(
            self.data ** exponent,
            parents=(self,),
            op=f"**{exponent}"
        )

        def _backward():

            self.grad += (
                exponent
                * self.data ** (exponent - 1)
                * out.grad
            )

        out._backward = _backward

        return out

    def __neg__(self):

        return self * -1

    def __sub__(self, other):

        return self + (-other)

    def __radd__(self, other):

        return self + other

    def __rmul__(self, other):

        return self * other

    def __rsub__(self, other):

        return (-self) + other

    def __matmul__(self, other):

        if not isinstance(other, Tensor):

            other = Tensor(other)

        assert self.data.ndim == 2
        assert other.data.ndim == 2

        out = Tensor(
            self.data @ other.data,
            parents=(self, other),
            op="@"
        )

        def _backward():

            self.grad += (
                out.grad @ other.data.T
            )

            other.grad += (
                self.data.T @ out.grad
            )

        out._backward = _backward

        return out

    def mean(self):

        out = Tensor(
            self.data.mean(),
            parents=(self,),
            op="mean"
        )

        def _backward():

            self.grad += (
                np.ones_like(self.data)
                * out.grad
                / self.data.size
            )

        out._backward = _backward

        return out

    def sum(self):

        out = Tensor(
            self.data.sum(),
            parents=(self,),
            op="sum"
        )

        def _backward():

            self.grad += (
                np.ones_like(self.data)
                * out.grad
            )

        out._backward = _backward

        return out

    def relu(self):

        out = Tensor(
            np.maximum(0, self.data),
            parents=(self,),
            op="ReLU"
        )

        def _backward():

            self.grad += (
                (self.data > 0) * out.grad
            )

        out._backward = _backward

        return out

    def backward(self):

        assert self.data.size == 1, (
            "backward() attend une sortie scalaire"
        )

        topo = []

        visited = set()

        def build_topology(node):

            if node not in visited:

                visited.add(node)

                for parent in node._parents:

                    build_topology(parent)

                topo.append(node)

        build_topology(self)

        # Réinitialiser les nœuds intermédiaires
        for node in topo:

            if node._parents:

                node.grad.fill(0)

        # La dérivée de la sortie par rapport
        # à elle-même vaut 1.
        self.grad = np.ones_like(self.data)

        for node in reversed(topo):

            node._backward()

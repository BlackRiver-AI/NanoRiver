from nanoriver.tensor import Tensor


x = Tensor(3.0)

y = x ** 2

y.backward()

print("y =", y.data)

print("dy/dx =", x.grad)

a = x ** 2
b = x * 3

y = a + b + 2

# Remise à zéro du gradient de la feuille avant une nouvelle passe arrière
x.grad.fill(0)

y.backward()

print("y =", y.data)

print("dy/dx =", x.grad)

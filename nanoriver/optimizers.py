def sgd_step(model, gradients, learning_rate):

    for name, grad in gradients.items():

        parameter = getattr(model, name)

        assert parameter.shape == grad.shape

        parameter -= learning_rate * grad

from ._residual_rms_autograd import fake_gradients, register_residual_rms_norm


def _fake_backward(grad_norm, grad_sum, summed, weight, inv_rms):
    return fake_gradients(summed, weight)


register_residual_rms_norm("residual_rms_norm", _fake_backward)

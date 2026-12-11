"""Temperature-aligned KL and per-tensor gradient purification."""
import torch
from torch.nn import functional as F


def entropy(logits):
    log_probability = F.log_softmax(logits.float(), dim=-1)
    return -(log_probability.exp() * log_probability).sum(-1)


@torch.no_grad()
def aligned_temperatures(student, teacher):
    target = 0.5 * (entropy(student) + entropy(teacher))
    temperatures = []
    for logits in (student, teacher):
        lower = torch.full_like(target, 0.05)
        upper = torch.full_like(target, 20.0)
        for _ in range(20):
            middle = (lower + upper) * 0.5
            above = entropy(logits.float() / middle[:, None]) > target
            upper = torch.where(above, middle, upper)
            lower = torch.where(above, lower, middle)
        temperatures.append((lower + upper) * 0.5)
    return temperatures


def temperature_kl(student, teacher):
    tau_student, tau_teacher = aligned_temperatures(student.detach(), teacher)
    log_student = F.log_softmax(student.float() / tau_student[:, None], dim=-1)
    log_teacher = F.log_softmax(teacher.float() / tau_teacher[:, None], dim=-1)
    return (log_teacher.exp() * (log_teacher - log_student)).sum(-1)


def purified_backward(task_loss, alignment_loss, parameters, groups=None, gradient_observer=None):
    # The two backward passes share the student forward graph.
    alignment_loss.backward(retain_graph=True)
    alignment_gradients = [parameter.grad.detach().clone() for parameter in parameters]
    for parameter in parameters:
        parameter.grad = None
    task_loss.backward()
    if gradient_observer is not None:
        gradient_observer()
    conflicts = 0
    if groups is None:
        blocks = [[i] for i in range(len(parameters))]
    else:
        indices = {id(parameter): i for i, parameter in enumerate(parameters)}
        blocks = [[indices[id(parameter)] for parameter in group] for group in groups]
    with torch.no_grad():
        for block in blocks:
            inner_product = sum((parameters[i].grad * alignment_gradients[i]).sum() for i in block)
            # Zero alignment gradients impose no first-order constraint.
            if inner_product < 0:
                norm2 = sum(alignment_gradients[i].square().sum() for i in block)
                for i in block:
                    parameters[i].grad.sub_(alignment_gradients[i] * (inner_product / norm2))
                conflicts += 1
    return conflicts

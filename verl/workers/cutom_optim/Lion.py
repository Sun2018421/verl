import torch
from torch.optim.optimizer import Optimizer, required
from typing import Tuple

class Lion(Optimizer):
    def __init__(
        self,
        optim_groups,
        lr: float = 3e-5,
        betas: Tuple[float, float] = (0.95, 0.98),
        weight_decay: float = 1.0,
    ):
        assert lr > 0.
        assert all([0. <= beta <= 1. for beta in betas])


        defaults = dict(
            lr = lr,
            betas = betas,
            weight_decay = weight_decay
        )

        super().__init__(optim_groups, defaults)


    @torch.no_grad()
    def step(self, closure = None):
        loss = None
        if closure is not None:
            loss = closure()


        for group in self.param_groups:
            for p in group['params']:
                if p.grad is None:
                    continue

                grad, lr, wd, beta1, beta2, state = p.grad, group['lr'], group['weight_decay'], *group['betas'], self.state[p]

                if len(state) == 0:
                    state['exp_avg'] = torch.zeros_like(p.data)
                
                exp_avg = state['exp_avg']
                update = exp_avg.clone().mul_(beta1).add(grad, alpha = 1 - beta1).sign_()

                # stepweight decay
                p.data.mul_(1 - lr * wd)

                # weight update
                p.add_(update, alpha = -lr)

                # decay the momentum running average coefficient
                exp_avg.mul_(beta2).add_(grad, alpha = 1 - beta2)

        return loss
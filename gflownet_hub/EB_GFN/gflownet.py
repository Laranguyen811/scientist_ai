import os, sys
import time
import copy
import random
import ipdb
from tqdm import tqdm
import gc
import logging
import os
import pathlib
import shutil
import time
from typing import (Any, Callable, 
                    Dict, List, 
                    Optional, Protocol, 
                    Tuple, bool)
import torch as T
import torch.nn as nn
import torch.nn.functional as F
import numpy as np

from network import make_mlp
from typing import Callable


def get_GFlowNet(type: str, 
                 xdim: int, 
                 args: object, 
                 device: T.device, 
                 net=None) -> object:
    '''
    Get a GFlowNet instance based on the specified type.

    Args:
        type (str): The type of GFlowNet to create ("tbrf" or "tblb").
        xdim (int): The dimensionality of the input data.
        args (Namespace): The arguments containing hyperparameters and settings.
        device (torch.device): The device to place the model on.
        net (nn.Module, optional): An optional pre-defined network to use. Defaults to None.

    Returns:
        GFlowNet_Randf_TB or GFlowNet_LearnedPb_TB: The created GFlowNet instance.
    
    >>> Example:
        >>> gfn = get_GFlowNet("tbrf", xdim=10, args=args, device=device)
        >>> print(gfn)
        (<GFlowNet_Randf_TB instance>)
    
    '''
    if type == "tbrf":
        return GFlowNet_Randf_TB(xdim=xdim, args=args, device=device, net=net)
    elif type == "tblb":
        return GFlowNet_LearnedPb_TB(xdim=xdim, args=args, device=device, net=net)
    else:
        raise NotImplementedError


class GFlowNet_Randf_TB:
    '''
    GFlowNet with random forward and backward transitions with Trajectory Balance (TB).
    '''
    # binary data, train w/ long DB loss
    def __init__(self, 
                 xdim: int, 
                 args: object, 
                 device: T.device, 
                 net=None):
        self.xdim = xdim
        self._hops = 0.
        # (bs, data_dim) -> (bs, data_dim)
        if net is None:
            self.model = make_mlp([xdim] + [args.hid] * args.hid_layers +
                              [3 * xdim], act=(nn.LeakyReLU() if args.leaky else nn.ReLU()), with_bn=args.gfn_bn)
        else:
            self.model = net
        self.model.to(device)

        self.logZ = nn.Parameter(T.tensor(0.))
        self.logZ.to(device)

        self.device = device

        self.exp_temp = args.temp
        self.rand_coef = args.rand_coef  # involving exploration
        self.init_zero = args.init_zero
        self.clip = args.clip
        self.l1loss = args.l1loss

        self.replay = None
        self.tau = args.tau if hasattr(args, "tau") else -1

        self.train_steps = args.train_steps

        param_list = [{'params': self.model.parameters(), 'lr': args.glr},
                      {'params': self.logZ, 'lr': args.zlr}]
        if args.opt == "adam":
            self.optimizer = T.optim.Adam(param_list, weight_decay=args.gfn_weight_decay)
        elif args.opt == "sgd":
            self.optimizer = T.optim.SGD(param_list, momentum=args.momentum, weight_decay=args.gfn_weight_decay)

    def backward_sample(self, 
                         x: T.Tensor, 
                         K: int, 
                         rand_coef: float = 0.) -> tuple[T.Tensor]:
        '''
        Sample a trajectory of length K starting from x using random forward and backward transitions.

        Args:
            x (T.Tensor): Initial state tensor of shape (batch_size, xdim).
            K (int): Number of steps to sample.
            rand_coef (float, optional): Coefficient for random exploration in forward transitions. Defaults to 0.

        Returns:
            tuple[torch.Tensor]: New state tensor, log probabilities of backward transitions.
        >>> Example:
            >>> x = T.zeros(4, 5)  # batch_size=4, xdim=5
            >>> K = 3
            >>> rand_coef = 0.1
            >>> gfn = GFlowNet_Randf_TB(xdim=5, args=args, device=T.device('cpu'))
            >>> x_new, logp_xprime2x = gfn.backward_sample(x, K, rand_coef)
            >>> print(x_new.shape, logp_xprime2x.shape)
            [torch.Size([4, 5]), torch.Size([4])]
        
        '''
        assert K > 0
        batch_size = x.size(0)

        # "backward"
        logp_xprime2x = T.zeros(batch_size).to(self.device)
        for step in range(K + 1):
            del_val_logits = self.model(x)[:, :2 * self.xdim]

            if step > 0:
                del_val_logits = del_val_logits.reshape(-1, self.xdim, 2)
                log_del_val_prob = del_val_logits.gather(1, del_locs.unsqueeze(2).repeat(1, 1, 2)).squeeze().log_softmax(1)
                logp_xprime2x = logp_xprime2x + log_del_val_prob.gather(1, deleted_val).squeeze(1)

            if step < K:
                if self.init_zero:
                    # mask = (x == 0).float()
                    mask = (x.abs() < 1e-8).float()
                else:
                    mask = (x < -0.5).float()
                del_locs = (0 - 1e9 * mask).softmax(1).multinomial(1)  # row sum not need to be 1
                deleted_val = x.gather(1, del_locs).long()
                del_values = torch.ones(batch_size, 1).to(self.device) * (0 if self.init_zero else -1)
                x = x.scatter(1, del_locs, del_values)
        return x, logp_xprime2x

    def forward_sample(self, 
                       x: T.Tensor, 
                       K: int, 
                       rand_coef: float = 0.) -> tuple[torch.Tensor, torch.Tensor]:
        '''
        Sample a forward trajectory from the GFlowNet.

        Args:
            x (T.Tensor): Initial state tensor of shape (batch_size, xdim).
            K (int): Number of forward steps to sample.
            rand_coef (float, optional): Randomness coefficient for stochastic updates. Defaults to 0.

        Returns:
            tuple[torch.Tensor, torch.Tensor]: New state tensor and log probabilities of forward transitions.
        
        >>> Example:
            >>> x_new, logp_x2xprime = gfn.forward_sample(x, K, rand_coef)
            >>> print(x_new.shape, logp_x2xprime.shape)
            [torch.Size([4, 5]), torch.Size([4])]
        '''

        # forward
        batch_size = x.shape[0]
        logp_x2xprime = T.zeros(batch_size).to(self.device)
        for step in range(K):
            logits = self.model(x)
            add_logits = logits[:, :2 * self.xdim]

            # those have been edited
            if self.init_zero:
                mask = (x != 0).float()
            else:
                mask = (x > -0.5).float()
            add_prob = (1 - mask) / (1e-9 + (1 - mask).sum(1)).unsqueeze(1)
            add_locs = add_prob.multinomial(1)
            add_val_logits = add_logits.reshape(-1, self.xdim, 2)
            add_val_prob = add_val_logits.gather(1, add_locs.unsqueeze(2).repeat(1, 1, 2)).squeeze().softmax(1)
            add_values = add_val_prob.multinomial(1)
            if rand_coef > 0:
                updates = torch.bernoulli(rand_coef * torch.ones(x.shape[0])).int().to(x.device)
                add_values = (1 - add_values) * updates[:, None] + add_values * (1 - updates[:, None])

            logp_x2xprime = logp_x2xprime + add_val_prob.log().gather(1, add_values).squeeze(1)  # (bs, 1) -> (bs,)

            if self.init_zero:
                add_values = 2 * add_values - 1

            x = x.scatter(1, add_locs, add_values.float())

        return x, logp_x2xprime  # leave MH step to out loop code

    def calculate_log_diff(self, 
                           logp_xprime2x: torch.Tensor,
                           logp_x2xprime: torch.Tensor) -> torch.Tensor:
        '''
        Calculate the log difference between the forward and backward transitions.

        Args:
            logp_xprime2x (T.Tensor): Log probabilities of backward transitions of shape (batch_size,).
            logp_x2xprime (T.Tensor): Log probabilities of forward transitions of shape (batch_size,).

        Returns:
            torch.Tensor: Log difference of shape (batch_size,).
        >>> Example:
            >>> log_diff = gfn.calculate_log_diff(logp_xprime2x, logp_x2xprime)
            >>> print(log_diff.shape)
            torch.Size([4])
        '''
        log_diff = logp_xprime2x - logp_x2xprime
        return log_diff

    def sample_gfn_randf_tb(self, batch_size: int) -> torch.Tensor:
        '''
        Sample a batch of states from the GFlowNet.

        Args:
            batch_size (int): Number of states to sample.

        Returns:
            T.Tensor: Sampled states of shape (batch_size, xdim).
        >>> Example:
            >>> samples = gfn.sample_gfn_randf_tb(batch_size=4)
            >>> print(samples.shape)
            torch.Size([4, gfn.xdim])
        
        '''
        self.model.eval()
        if self.init_zero:
            x = torch.zeros((batch_size, self.xdim)).to(self.device)
        else:
            x = -1 * torch.ones((batch_size, self.xdim)).to(self.device)

        for step in range(self.xdim + 1):
            if step < self.xdim:
                logits = self.model(x)
                add_logits, _ = logits[:, :2 * self.xdim], logits[:, 2 * self.xdim:]

                if self.init_zero:
                    mask = (x != 0).float()
                else:
                    mask = (x > -0.5).float()
                add_prob = (1 - mask) / (1e-9 + (1 - mask).sum(1)).unsqueeze(1)
                add_locs = add_prob.multinomial(1)  # row sum not need to be 1

                add_val_logits = add_logits.reshape(-1, self.xdim, 2)
                add_val_prob = add_val_logits.gather(1, add_locs.unsqueeze(2).repeat(1, 1, 2)).squeeze().softmax(1)
                add_values = add_val_prob.multinomial(1)

                if self.init_zero:
                    add_values = 2 * add_values - 1

                x = x.scatter(1, add_locs, add_values.float())
        return x

    def cal_logp(self, data: T.Tensor, num: int)-> T.Tensor:
        '''
        Calculate the log probability of the given data using the GFlowNet.

        Args:
            data (torch.Tensor): Input data of shape (batch_size, xdim).
            num (int): Number of samples to use for estimation.

        Returns:
            torch.Tensor: Mean log probability of the batch.
        >>> Example:
            >>> logp = gfn.cal_logp(torch.randn(4, gfn.xdim), num=10)
            >>> print(logp)
            torch.Size([])
        '''
        logp_ls = []
        for _ in range(num):
            _, _, _, mle_loss, = tb_mle_randf_loss(lambda inp: T.tensor(0.).to(self.device),
                                                     self, data.shape[0], back_ratio=1, data=data)
            logpj = - mle_loss.detach().cpu() - T.tensor(num).log()
            logp_ls.append(logpj.reshape(logpj.shape[0], -1))

        batch_logp = T.logsumexp(T.cat(logp_ls, dim=1), dim=1)  # (bs,)
        return batch_logp.mean()

    def evaluate_gfn_randf_tb(self, loader: torch.utils.data.DataLoader, 
                              preprocess: Callable, 
                              num: int, 
                              use_tqdm:bool = False) -> torch.Tensor:
        '''
        Evaluate the GFlowNet using random forward and backward passes on the given data loader.

        Args:
            loader (torch.utils.data.DataLoader): Data loader providing the input data.
            preprocess (Callable): Preprocessing function to apply to the input data.
            num (int): Number of samples to use for estimation.
            use_tqdm (bool, optional): Whether to display a progress bar. Defaults to False.

        Returns:
            torch.Tensor: Mean log probability of the batch.
        >>> Example:
            >>> logp = gfn.evaluate_gfn_randf_tb(loader, preprocess, num=10)
            >>> print(logp)
            torch.Size([])
        '''
        logps = []
        if use_tqdm:
            pbar = tqdm(loader)
        else:
            pbar = loader

        if hasattr(pbar, "set_description"):
            pbar.set_description("Calculating likelihood")
        self.model.eval()
        for x, _ in pbar:
            x = preprocess(x.to(self.device))
            logp = self.cal_logp(x, num)
            logps.append(logp.reshape(-1))
            if hasattr(pbar, "set_postfix"):
                pbar.set_postfix({"logp": f"{T.cat(logps).mean().item():.2f}"})

        return T.cat(logps).mean()

    def train_gfn(self, batch_size: int, 
              scorer: Callable, 
              silent: bool = False, 
              data: Optional[Any] = None, 
              back_ratio: float = 0.,)-> Tuple[float, float]: #mle_coef=0., kl_coef=0., kl2_coef=0., pdb=False):
        '''
        Trains the GFlowNet model using the specified scorer and training parameters.

        Args:
            batch_size (int): Size of each training batch.
            scorer (Callable): Function to compute the score for a given input.
            silent (bool, optional): Whether to suppress progress output. Defaults to False.
            data (Optional[Any], optional): Additional data for training. Defaults to None.
            back_ratio (float, optional): Ratio of backward loss in training. Defaults to 0.

        Returns:
            Tuple[float, float]: Mean GFlowNet loss and mean logZ over the training steps.
        >>> Example:
            >>> mean_loss, mean_logZ = gfn.train_gfn(batch_size=32, scorer=scorer)
            >>> print(mean_loss, mean_logZ)
            [mean_loss, mean_logZ]
        '''
        # scorer: x -> logp
        if silent:
            pbar = range(self.train_steps)
        else:
            pbar = tqdm(range(self.train_steps))
            curr_lr = self.optimizer.param_groups[0]['lr']
            pbar.set_description(f"Lr={curr_lr:.1e}")

        train_loss = []
        train_mle_loss = []
        train_logZ = []
        # train_kl_loss = []
        self.model.train()
        self.model.zero_grad()
        T.cuda.empty_cache()

        for _ in pbar:
            gfn_loss, forth_loss, back_loss, mle_loss = \
                tb_mle_randf_loss(scorer, self, batch_size, back_ratio=back_ratio, data=data)
            gfn_loss, forth_loss, back_loss, mle_loss = \
                gfn_loss.mean(), forth_loss.mean(), back_loss.mean(), mle_loss.mean()

            loss = gfn_loss

            self.optimizer.zero_grad()
            loss.backward()
            if self.clip > 0:
                T.nn.utils.clip_grad_norm_(self.model.parameters(), max_norm=self.clip, norm_type="inf")
            self.optimizer.step()

            train_loss.append(gfn_loss.item())
            train_mle_loss.append(mle_loss.item())
            train_logZ.append(self.logZ.item())

            if not silent:
                pbar.set_postfix({"MLE": "{:.2e}".format(mle_loss.item()),
                                  "GFN": "{:.2e}".format(gfn_loss.item()),
                                  "Forth": "{:.2e}".format(forth_loss.item()),
                                  "Back": "{:.2e}".format(back_loss.item()),
                                  "LogZ": "{:.2e}".format(self.logZ.item()),
                                  })

        return np.mean(train_loss),  np.mean(train_logZ)


def tb_mle_randf_loss(ebm_model:T.nn.Module, 
                      gfn:Any, 
                      batch_size: int, 
                      back_ratio: float = 0., 
                      data:Any=None)-> Tuple[T.Tensor, T.Tensor, T.Tensor, T.Tensor]:
    '''

    Compute the GFlowNet loss, forth loss, back loss, and MLE loss for a batch.

    Args:
        ebm_model (T.nn.Module): The energy-based model.
        gfn (Any): The GFlowNet model wrapper.
        batch_size (int): The batch size.
        back_ratio (float, optional): The ratio of backward samples. Defaults to 0.
        data (Any, optional): The data for backward loss computation. Defaults to None.

    Returns:
        Tuple[T.Tensor, T.Tensor, T.Tensor, T.Tensor]: The GFlowNet loss, forth loss, back loss, and MLE loss.
    >>> Example:
        >>> ebm_model = T.nn.Linear(10, 1)
        >>> gfn = SomeGFlowNetWrapper()
        >>> batch_size = 32
        >>> back_ratio = 0.5
        >>> data = None
        >>> tb_mle_randf_loss(ebm_model, gfn, batch_size, back_ratio, data)
        (gfn_loss, forth_loss, back_loss, mle_loss) = tb_mle_randf_loss(ebm_model, gfn, batch_size, back_ratio, data)
        print(gfn_loss, forth_loss, back_loss, mle_loss)
        [gfn_loss, forth_loss, back_loss, mle_loss]
    '''
    if back_ratio < 1.:
        if gfn.init_zero:
            x = T.zeros((batch_size, gfn.xdim)).to(gfn.device)
        else:
            x = -1 * T.ones((batch_size, gfn.xdim)).to(gfn.device)

        log_pf = 0.
        for step in range(gfn.xdim + 1):
            logits = gfn.model(x)
            add_logits, _ = logits[:, :2 * gfn.xdim], logits[:, 2 * gfn.xdim:]

            if step < gfn.xdim:
                # mask those that have been edited
                if gfn.init_zero:
                    mask = (x != 0).float()
                else:
                    mask = (x > -0.5).float()
                add_prob = (1 - mask) / (1e-9 + (1 - mask).sum(1)).unsqueeze(1)
                add_locs = add_prob.multinomial(1)

                add_val_logits = add_logits.reshape(-1, gfn.xdim, 2)
                add_val_prob = add_val_logits.gather(1, 
                                                     add_locs.unsqueeze(2).repeat(1, 1, 2)).squeeze().softmax(1)
                add_values = add_val_prob.multinomial(1)

                if gfn.rand_coef > 0:
                    # updates = torch.distributions.Bernoulli(probs=gfn.rand_coef).sample(sample_shape=torch.Size([x.shape[0]]))
                    updates = T.bernoulli(gfn.rand_coef * T.ones(x.shape[0])).int().to(x.device)
                    add_values = (1 - add_values) * updates[:, None] + add_values * (1 - updates[:, None])

                log_pf = log_pf + add_val_prob.log().gather(1, add_values).squeeze(1)  # (bs, 1) -> (bs,)

                if gfn.init_zero:
                    add_values = 2 * add_values - 1

                x = x.scatter(1, add_locs, add_values.float())

        assert T.all(x != 0) if gfn.init_zero else T.all(x >= 0)

        score_value = ebm_model(x)
        if gfn.l1loss:
            forth_loss = F.smooth_l1_loss(gfn.logZ + log_pf - score_value, T.zeros_like(score_value))
        else:
            forth_loss = (gfn.logZ + log_pf - score_value) ** 2
    else:
        forth_loss = T.tensor(0.).to(gfn.device)

    # traj is from given data back to s0, sample w/ unif back prob
    mle_loss = T.tensor(0.).to(gfn.device)
    if back_ratio <= 0.:
        back_loss = T.tensor(0.).to(gfn.device)
    else:
        assert data is not None
        x = data
        batch_size = x.size(0)
        back_loss = T.zeros(batch_size).to(gfn.device)

        for step in range(gfn.xdim + 1):
            logits = gfn.model(x)
            del_val_logits, _ = logits[:, :2 * gfn.xdim], logits[:, 2 * gfn.xdim:]

            if step > 0:
                del_val_logits = del_val_logits.reshape(-1, gfn.xdim, 2)
                log_del_val_prob = del_val_logits.gather(1, 
                                                         del_locs.unsqueeze(2).repeat(1, 1, 2)).squeeze().log_softmax(1)
                mle_loss = mle_loss + log_del_val_prob.gather(1, deleted_val).squeeze(1)

            if step < gfn.xdim:
                if gfn.init_zero:
                    mask = (x.abs() < 1e-8).float()
                else:
                    mask = (x < -0.5).float()
                del_locs = (0 - 1e9 * mask).softmax(1).multinomial(1)  # row sum not need to be 1
                deleted_val = x.gather(1, del_locs).long()
                del_values = T.ones(batch_size, 1).to(gfn.device) * (0 if gfn.init_zero else -1)
                x = x.scatter(1, del_locs, del_values)

    # if back_ratio > 0.:
        if gfn.l1loss:
            back_loss = F.smooth_l1_loss(
                gfn.logZ + mle_loss - 
                ebm_model(data).detach(), 
                T.zeros_like(mle_loss))
        else:
            back_loss = (gfn.logZ + mle_loss - ebm_model(data).detach()) ** 2

    gfn_loss = (1 - back_ratio) * forth_loss + back_ratio * back_loss

    return gfn_loss, forth_loss, back_loss, mle_loss


class GFlowNet_LearnedPb_TB:
    '''
    GFlowNet with learned transition probabilities for the TB (Trajectory Balance) objective.
    '''
    def __init__(self, xdim: int, 
                 args: Any, 
                 device: T.device, 
                 net: Optional[nn.Module] = None):
        self.xdim = xdim
        self._hops = 0.
        # (bs, data_dim) -> (bs, data_dim)
        if net is None:
            self.model = make_mlp([xdim] + [args.hid] * args.hid_layers +
                              [3 * xdim], 
                              act=(nn.LeakyReLU() if args.leaky else nn.ReLU()), 
                              with_bn=args.gfn_bn)
        else:
            self.model = net
        self.model.to(device)

        self.logZ = nn.Parameter(T.tensor(0.))
        self.logZ.to(device)
        self.device = device

        self.exp_temp = args.temp
        self.rand_coef = args.rand_coef  # involving exploration
        self.init_zero = args.init_zero
        self.clip = args.clip
        self.l1loss = args.l1loss

        self.replay = None
        self.tau = args.tau if hasattr(args, "tau") else -1

        self.train_steps = args.train_steps
        param_list = [{'params': self.model.parameters(), 'lr': args.glr},
                      {'params': self.logZ, 'lr': args.zlr}]
        if args.opt == "adam":
            self.optimizer = T.optim.Adam(param_list)
        elif args.opt == "sgd":
            self.optimizer = T.optim.SGD(param_list, momentum=args.momentum)

    def define_log_probs(self, x: T.Tensor, K: int) -> Tuple[T.Tensor, T.Tensor]:
        '''
        Define the log probabilities for the forward and backward transitions.

        Args:
            x (T.Tensor): Input tensor of shape (batch_size, xdim).
            K (int): Number of steps to consider for the transitions.

        Returns:
            Tuple[T.Tensor, T.Tensor]: Log probabilities for the backward and forward transitions.
        >>> Example:
            >>> x = T.randn(4, xdim)
            >>> K = 3
            >>> logp_xprime2x, logp_x2xprime = gfn.define_log_probs(x, K)
            >>> print(logp_xprime2x, logp_x2xprime)
            [logp_xprime2x, logp_x2xprime]
        '''
        assert K > 0
        batch_size = x.size(0)

        logp_xprime2x = T.zeros(batch_size, device=self.device)
        logp_x2xprime = T.zeros(batch_size, device=self.device)

        return logp_xprime2x, logp_x2xprime
    
    def backward_sample(self,
                        batch_size: int,
                        x: T.Tensor, 
                        K: int) -> Tuple[T.Tensor, T.Tensor]:
        '''
        Perform backward sampling for the given input tensor.

        Args:
            x (T.Tensor): Input tensor of shape (batch_size, xdim).
            K (int): Number of steps to consider for the transitions.

        Returns:
            Tuple[T.Tensor, T.Tensor]: Log probabilities for the backward and forward transitions.
        >>> Example:
            >>> x = T.randn(4, xdim)
            >>> K = 3
            >>> logp_xprime2x, logp_x2xprime = gfn.backward_sample(x, K)
            >>> print(logp_xprime2x, logp_x2xprime)
            [logp_xprime2x, logp_x2xprime]
        '''
        # "backward"
        for step in range(K + 1):
            logits = self.model(x)
            add_logits, del_logits = logits[:, :2 * self.xdim], logits[:, 2 * self.xdim:]

            if step > 0:
                if self.init_zero:
                    mask = (x != 0).unsqueeze(2).repeat(1, 1, 2).reshape(batch_size, 2 * self.xdim).float()
                else:
                    mask = (x > -0.5).unsqueeze(2).repeat(1, 1, 2).reshape(batch_size, 2 * self.xdim).float()
                add_sample = del_locs * 2 + (deleted_values == 1).long()  # whether it's init_zero, this holds true
                logp_xprime2x = logp_xprime2x + (add_logits - 1e9 * mask).log_softmax(1).gather(1,add_sample).squeeze(1)

            if step < K:
                if self.init_zero:
                    mask = (x.abs() < 1e-8).float()
                else:
                    mask = (x < -0.5).float()
                del_logits = (del_logits - 1e9 * mask).float()
                del_locs = del_logits.softmax(1).multinomial(1)  # row sum not need to be 1
                del_values = T.ones(batch_size, 1).to(self.device) * (0 if self.init_zero else -1)
                deleted_values = x.gather(1, del_locs)
                logp_x2xprime = logp_x2xprime + del_logits.float().log_softmax(1).gather(1, del_locs).squeeze(1)
                x = x.scatter(1, del_locs, del_values)

        return logp_xprime2x, logp_x2xprime

    def forward_sample(self, x: T.Tensor, K: int) -> Tuple[T.Tensor, T.Tensor]:
        '''
        Perform forward sampling for the given input tensor.

        Args:
            x (T.Tensor): Input tensor of shape (batch_size, xdim).
            K (int): Number of steps to consider for the transitions.

        Returns:
            Tuple[T.Tensor, T.Tensor]: Sampled tensor and the difference of log probabilities for the backward and forward transitions.
        
        >>> Example:
            >>> x = T.randn(4, xdim)
            >>> K = 3
            >>> sampled_x, logp_diff = gfn.forward_sample(x, K)
            >>> print(sampled_x, logp_diff)
            [sampled_x, logp_diff]
        '''
        # forward
        for step in range(K + 1):
            logits = self.model(x)
            add_logits, del_logits = logits[:, :2 * self.xdim], logits[:, 2 * self.xdim:]

            if step > 0:
                if self.init_zero:
                    mask = (x.abs() < 1e-8).float()
                else:
                    mask = (x < 0).float()
                logp_xprime2x = logp_xprime2x + (del_logits - 1e9 * mask).log_softmax(1).gather(1, add_locs).squeeze(1)

            if step < K:
                # those have been edited
                if self.init_zero:
                    mask = (x != 0).unsqueeze(2).repeat(1, 1, 2).reshape(batch_size, 2 * self.xdim).float()
                else:
                    mask = (x > -0.5).unsqueeze(2).repeat(1, 1, 2).reshape(batch_size, 2 * self.xdim).float()
                add_logits = (add_logits - 1e9 * mask).float()
                add_prob = add_logits.softmax(1)

                # haven't used rand coef here
                add_sample = add_prob.multinomial(1)  # row sum not need to be 1
                if self.init_zero:
                    add_locs, add_values = add_sample // 2, 2 * (add_sample % 2) - 1
                else:
                    add_locs, add_values = add_sample // 2, add_sample % 2

                logp_x2xprime = logp_x2xprime + add_logits.log_softmax(1).gather(1, add_sample).squeeze(1)
                x = x.scatter(1, add_locs, add_values.float())

        return x, logp_xprime2x - logp_x2xprime  # leave MH step to out loop code

    def sample(self, batch_size: int) -> T.Tensor:
        '''
        Sample a batch of tensors from the model.

        Args:
            batch_size (int): Number of samples to generate.

        Returns:
            T.Tensor: Sampled tensor of shape (batch_size, xdim).
        >>> Example:
            >>> gfn = YourGFlowNetModel()
            >>> batch_size = 4
            >>> samples = gfn.sample(batch_size)
            >>> print(samples)
            >>> samples.shape
            torch.Size([batch_size, gfn.xdim])
        '''
        self.model.eval()
        if self.init_zero:
            x = T.zeros((batch_size, self.xdim)).to(self.device)
        else:
            x = -1 * T.ones((batch_size, self.xdim)).to(self.device)

        for step in range(self.xdim + 1):
            logits = self.model(x)
            add_logits, del_logits = logits[:, :2 * self.xdim], logits[:, 2 * self.xdim:]

            # those have been edited
            if self.init_zero:
                mask = (x != 0).unsqueeze(2).repeat(1, 1, 2).reshape(batch_size, 2 * self.xdim).float()
            else:
                mask = (x > -0.5).unsqueeze(2).repeat(1, 1, 2).reshape(batch_size, 2 * self.xdim).float()
            add_prob = (add_logits - 1e9 * mask).float().softmax(1)

            if step < self.xdim:
                # add_prob = add_prob ** (1 / self.exp_temp)
                add_sample = add_prob.multinomial(1)  # row sum not need to be 1
                if self.init_zero:
                    add_locs, add_values = add_sample // 2, 2 * (add_sample % 2) - 1
                else:
                    add_locs, add_values = add_sample // 2, add_sample % 2

                x = x.scatter(1, add_locs, add_values.float())
        return x

    def cal_logp(self, data: Any, num: int) -> T.Tensor:
        '''
        Calculate the log probability of the given data.

        Args:
            data (Any): Input data tensor.
            num (int): Number of samples to use for estimation.

        Returns:
            T.Tensor: Estimated log probability of the data.
        >>> Example:
            >>> gfn = YourGFlowNetModel()
            >>> data = T.randn(4, gfn.xdim)
            >>> num = 3
            >>> logp = gfn.cal_logp(data, num)
            >>> print(logp)
            >>> logp.shape
            torch.Size([4])
        '''
        logp_ls = []
        for _ in range(num):
            _, _, _, mle_loss, data_log_pb = tb_mle_learnedpb_loss(
                lambda inp: T.tensor(0.).to(self.device), 
                self, data.shape[0], back_ratio=1, data=data)
            logpj = - mle_loss.detach().cpu() - data_log_pb.detach().cpu()
            logp_ls.append(logpj.reshape(logpj.shape[0], -1))
        batch_logp = T.logsumexp(T.cat(logp_ls, dim=1), dim=1)  # (bs,)

        return batch_logp.mean() - T.tensor(num).log()

    def evaluate(self, loader: Any, 
                 preprocess: Any, 
                 num: int, 
                 use_tqdm: bool = False)-> T.Tensor:
        '''
        Evaluate the model on the given data loader.

        Args:
            loader (Any): Data loader providing input data.
            preprocess (Any): Preprocessing function to apply to the input data.
            num (int): Number of samples to use for log probability estimation.
            use_tqdm (bool, optional): Whether to display a progress bar. Defaults to False.

        Returns:
            T.Tensor: Mean log probability of the data.
        
        >>> Example:
            >>> gfn = YourGFlowNetModel()
            >>> loader = YourDataLoader()
            >>> preprocess = lambda x: x  # Replace with your preprocessing function
            >>> num = 3
            >>> logp = gfn.evaluate(loader, preprocess, num)
            >>> print(logp)
            >>> logp.shape
            torch.Size([])
    
        '''
        logps = []
        if use_tqdm:
            pbar = tqdm(loader)
        else:
            pbar = loader

        if hasattr(pbar, "set_description"):
            pbar.set_description("Calculating likelihood")
        self.model.eval()
        for x, _ in pbar:
            x = preprocess(x.to(self.device))
            logp = self.cal_logp(x, num)
            logps.append(logp.reshape(-1))
            if hasattr(pbar, "set_postfix"):
                pbar.set_postfix({"logp": f"{T.cat(logps).mean().item():.2f}"})

        return T.cat(logps).mean()

    def train(self, batch_size: int, 
              scorer: Any, 
              silent: bool = False,
              data: Any = None, 
              back_ratio: float = 0.) -> Tuple[float, float]:
        '''
        Train the model for a specified number of steps.

        Args:
            batch_size (int): Size of each training batch.
            scorer (Any): Scoring function for the model.
            silent (bool, optional): Whether to suppress progress output. Defaults to False.
            data (Any, optional): Additional data for training. Defaults to None.
            back_ratio (float, optional): Ratio of backward loss. Defaults to 0.

        Returns:
            Tuple[float, float]: Mean training loss and mean logZ.
        >>> Example:
            >>> gfn = YourGFlowNetModel()
            >>> batch_size = 32
            >>> scorer = YourScorer()
            >>> mean_loss, mean_logZ = gfn.train(batch_size, scorer)
            >>> print(mean_loss, mean_logZ)
            [0.2, 1.5]
        '''
        if silent:
            pbar = range(self.train_steps)
        else:
            pbar = tqdm(range(self.train_steps))
            curr_lr = self.optimizer.param_groups[0]['lr']
            pbar.set_description(f"Alg: GFN LongDB Training, Lr={curr_lr:.1e}")

        train_loss = []
        train_mle_loss = []
        train_logZ = []
        self.model.train()
        self.model.zero_grad()
        T.cuda.empty_cache()

        for _ in pbar:
            gfn_loss, forth_loss, back_loss, mle_loss, data_log_pb = \
                tb_mle_learnedpb_loss(scorer, self, batch_size, 
                                      back_ratio=back_ratio, data=data)
            gfn_loss, forth_loss, back_loss, mle_loss, data_log_pb = \
                gfn_loss.mean(), 
            forth_loss.mean(), 
            back_loss.mean(), 
            mle_loss.mean(), 
            data_log_pb.mean()

            loss = gfn_loss

            self.optimizer.zero_grad()
            loss.backward()
            if self.clip > 0:
                T.nn.utils.clip_grad_norm_(self.model.parameters(), 
                                           max_norm=self.clip, norm_type="inf")
            self.optimizer.step()

            train_loss.append(gfn_loss.item())
            train_mle_loss.append(mle_loss.item())
            train_logZ.append(self.logZ.item())

            if not silent:
                pbar.set_postfix({"MLE": "{:.2e}".format(mle_loss.item()),
                                  "GFN": "{:.2e}".format(gfn_loss.item()),
                                  "Forth": "{:.2e}".format(forth_loss.item()),
                                  "Back": "{:.2e}".format(back_loss.item()),
                                  "LogZ": "{:.2e}".format(self.logZ.item()),
                                  })

        return np.mean(train_loss), np.mean(train_logZ)


def tb_mle_learnedpb_loss(ebm_model: nn.Module, 
                          gfn:Any, 
                          batch_size: int, 
                          back_ratio: float = 0., 
                          data=None) -> Tuple[T.Tensor, T.Tensor, T.Tensor, T.Tensor, T.Tensor]:
    '''
    Compute the trajectory-based maximum likelihood estimation loss for the learned policy.

    Args:
        ebm_model (nn.Module): Energy-based model.
        gfn (Any): GFlowNet model.
        batch_size (int): Size of each training batch.
        back_ratio (float, optional): Ratio of backward loss. Defaults to 0.
        data (Any, optional): Additional data for training. Defaults to None.

    Returns:
        Tuple[T.Tensor, T.Tensor, T.Tensor, T.Tensor, T.Tensor]: GFlowNet loss, forward loss, backward loss, MLE loss, and data log probability.
    >>> Example:
    >>> ebm_model = YourEBMModel()
    >>> gfn = YourGFlowNetModel()
    >>> batch_size = 32
    >>> gfn_loss, forth_loss, back_loss, mle_loss, data_log_pb = tb_mle_learnedpb_loss(ebm_model, gfn, batch_size)
    >>> print(gfn_loss, forth_loss, back_loss, mle_loss, data_log_pb)
        [[0.0, 0.0, 0.0, 0.0, 0.0]]
    '''
    # traj is from s0 -> sf, sample by current gfn policy
    if back_ratio < 1.:
        if gfn.init_zero:
            x = T.zeros((batch_size, gfn.xdim)).to(gfn.device)
        else:
            # -1 denotes "have not been edited"
            x = -1 * T.ones((batch_size, gfn.xdim)).to(gfn.device)

        # forth_loss = 0.
        log_pb = 0.
        log_pf = 0.
        for step in range(gfn.xdim + 1):
            logits = gfn.model(x)
            add_logits, del_logits = logits[:, :2 * gfn.xdim], logits[:, 2 * gfn.xdim:]

            if step > 0:
                if gfn.init_zero:
                    mask = (x.abs() < 1e-8).float()
                else:
                    mask = (x < 0).float()
                log_pb = log_pb + (del_logits - 1e9 * mask).log_softmax(1).gather(1, add_locs).squeeze(1)
                # log_pb = log_pb + torch.tensor(1 / step).log().to(gfn.device)

            if step < gfn.xdim:
                # mask those that have been edited
                if gfn.init_zero:
                    mask = (x != 0).unsqueeze(2).repeat(1, 1, 2).reshape(batch_size, 2 * gfn.xdim).float()
                else:
                    mask = (x > -0.5).unsqueeze(2).repeat(1, 1, 2).reshape(batch_size, 2 * gfn.xdim).float()

                add_logits = (add_logits - 1e9 * mask).float()
                add_prob = add_logits.softmax(1)

                add_prob = add_prob ** (1 / gfn.exp_temp)
                add_prob = add_prob / (1e-9 + add_prob.sum(1, keepdim=True))
                add_prob = (1 - gfn.rand_coef) * add_prob + \
                           gfn.rand_coef * (1 - mask) / (1e-9 + (1 - mask).sum(1)).unsqueeze(1)

                add_sample = add_prob.multinomial(1)
                if gfn.init_zero:
                    add_locs, add_values = add_sample // 2, 2 * (add_sample % 2) - 1
                else:
                    add_locs, add_values = add_sample // 2, add_sample % 2
                # P_F
                log_pf = log_pf + add_logits.log_softmax(1).gather(1, add_sample).squeeze(1)
                # update x
                x = x.scatter(1, add_locs, add_values.float())

        assert T.all(x != 0) if gfn.init_zero else T.all(x >= 0)

        score_value = ebm_model(x)
        if gfn.l1loss:
            forth_loss = F.smooth_l1_loss(gfn.logZ + log_pf - log_pb - score_value, T.zeros_like(score_value))
        else:
            forth_loss = ((gfn.logZ + log_pf - log_pb - score_value) ** 2)
    else:
        forth_loss = T.tensor(0.).to(gfn.device)

    mle_loss = T.tensor(0.).to(gfn.device)  # log_pf
    if back_ratio <= 0.:
        data_log_pb = T.tensor(0.).to(gfn.device)
        back_loss = T.tensor(0.).to(gfn.device)
    else:
        assert data is not None
        x = data
        batch_size = x.size(0)
        data_log_pb = T.zeros(batch_size).to(gfn.device)

        for step in range(gfn.xdim + 1):
            logits = gfn.model(x)
            add_logits, del_logits = logits[:, :2 * gfn.xdim], logits[:, 2 * gfn.xdim:]

            if step > 0:
                if gfn.init_zero:
                    mask = (x != 0).unsqueeze(2).repeat(1, 1, 2).reshape(batch_size, 2 * gfn.xdim).float()
                else:
                    mask = (x > -0.5).unsqueeze(2).repeat(1, 1, 2).reshape(batch_size, 2 * gfn.xdim).float()

                add_sample = del_locs * 2 + (deleted_values == 1).long()  # whether it's init_zero, this holds true
                add_logits = (add_logits - 1e9 * mask).float()
                mle_loss = mle_loss + add_logits.log_softmax(1).gather(1, add_sample).squeeze(1)

            if step < gfn.xdim:
                if gfn.init_zero:
                    # mask = (x == 0).float()
                    mask = (x.abs() < 1e-8).float()
                else:
                    mask = (x < -0.5).float()
                del_logits = (del_logits - 1e9 * mask).float()
                del_prob = del_logits.softmax(1)
                del_prob = (1 - gfn.rand_coef) * del_prob + gfn.rand_coef * (1 - mask) / (1e-9 + (1 - mask).sum(1)).unsqueeze(1)
                del_locs = del_prob.multinomial(1)  # row sum not need to be 1
                deleted_values = x.gather(1, del_locs)
                data_log_pb = data_log_pb + del_logits.log_softmax(1).gather(1, del_locs).squeeze(1)

                del_values = T.ones(batch_size, 1).to(gfn.device) * (0 if gfn.init_zero else -1)
                x = x.scatter(1, del_locs, del_values)

        if gfn.l1loss:
            back_loss = F.smooth_l1_loss(gfn.logZ + mle_loss - data_log_pb - ebm_model(data).detach(), T.zeros_like(mle_loss))
        else:
            back_loss = ((gfn.logZ + mle_loss - data_log_pb - ebm_model(data).detach()) ** 2)

    gfn_loss = (1 - back_ratio) * forth_loss + back_ratio * back_loss
    mle_loss = - mle_loss

    return gfn_loss, forth_loss, back_loss, mle_loss, data_log_pb








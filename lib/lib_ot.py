#!/usr/bin/env python
# -*- coding: utf-8 -*-
# @Time    : 5/23/2021 9:56 AM
# @Author  : Guofeng Mei
# @Email   : Guofeng.Mei@student.uts.edu.au
# @File    : wasserstein.py
# @Software: PyCharm
from copy import copy

import torch
import torch.nn.functional as F
from torch import nn


def compute_entropy(p):
    log_p = torch.log(p + 1e-8)
    return -torch.sum(log_p * p - p, dim=-1)


def compute_kl(p, q):
    log_ratio = torch.log(p + 1e-8) - torch.log(q + 1e-8)
    return torch.sum(p * log_ratio - p + q, dim=-1)


def log_boltzmann_kernel(cost, u, v, epsilon):
    kernel = (-cost + u.unsqueeze(-1) + v.unsqueeze(-2)) / epsilon
    return kernel


def sum_dot(x, y):
    return torch.sum(x * y, dim=(-1, -2))


def compute_fun(cost, pi, p, q, alpha=0.1, beta=0.1):
    """
    :param cost: [bs, m, n]
    :param pi: [bs, m, n]
    :param p: [bs, m]
    :param q: [bs, n]
    :param alpha: constant
    :param beta: constant
    :return: <C, Pi> + alpha * KL(P_i1_m||mu_s) + eta2 * KL(P_i.T1_n||mu_t)
    """
    p_kl = compute_kl(pi.sum(dim=-1), p)
    q_kl = compute_kl(pi.sum(dim=-2), q)
    c_pi = sum_dot(cost, pi)
    return c_pi + alpha * p_kl + beta * q_kl


def compute_g_primal(cost, p, q, u, v, epsilon, alpha=0.1, beta=0.1):
    log_pi = log_boltzmann_kernel(cost, u, v, epsilon)
    pi = torch.exp(log_pi)
    pi_p = pi.sum(dim=-1)
    pi_q = pi.sum(dim=-2)
    g = sum_dot(cost, pi) + alpha * compute_kl(pi_p, p) + beta * compute_kl(pi_q, q) - epsilon * compute_entropy(pi)
    return g


def compute_g_dual(cost, p, q, u, v, epsilon=0.1, alpha=0.1, beta=0.1):
    log_pi = log_boltzmann_kernel(cost, u, v, epsilon)
    pi = torch.exp(log_pi)
    p_fun = torch.sum(torch.exp(- u / alpha) * p)
    q_fun = torch.sum(torch.exp(- v / alpha) * q)
    fun = epsilon * pi.sum(dim=-1) + alpha * p_fun + beta * q_fun
    return fun


def sinkhorn(cost, p, q, epsilon=1e-2, thresh=1e-2, max_iter=100):
    # Initialise approximation vectors in log domain
    u = torch.zeros_like(p).to(p)
    v = torch.zeros_like(q).to(q)
    # Stopping criterion, sinkhorn iterations
    for i in range(max_iter):
        u0, v0 = u, v
        # u^{l+1} = a / (K v^l)
        K = log_boltzmann_kernel(cost, u, v, epsilon)
        u_ = torch.log(p + 1e-8) - torch.logsumexp(K, dim=-1)
        u = epsilon * u_ + u
        # v^{l+1} = b / (K^T u^(l+1))
        Kt = log_boltzmann_kernel(cost, u, v, epsilon).transpose(-2, -1)
        v_ = torch.log(q + 1e-8) - torch.logsumexp(Kt, dim=-1)
        v = epsilon * v_ + v
        # Size of the change we have performed on u
        diff = torch.sum(torch.abs(u - u0), dim=-1) + torch.sum(torch.abs(v - v0), dim=-1)
        mean_diff = torch.mean(diff)
        if mean_diff.item() < thresh:
            break
    # Transport plan pi = diag(a)*K*diag(b)
    K = log_boltzmann_kernel(cost, u, v, epsilon)
    gamma = torch.exp(K)
    # Sinkhorn distance
    # cost = torch.sum(pi * cost, dim=(-2, -1))
    return gamma


def sinkhorn_uot(cost, p, q, epsilon=0.01, alpha=0.5, beta=0.5, thresh=1e-3, max_iter=100):
    """
    Sinkhorn algorithm for entropic-regularized Unbalanced Optimal Transport.
    """
    # Initialization
    u = torch.zeros_like(p).to(p)
    v = torch.zeros_like(q).to(q)
    gamma = torch.zeros_like(cost)
    for i in range(max_iter):
        u_old = copy(u)
        v_old = copy(v)
        # sinkhorn update
        log_pi = log_boltzmann_kernel(cost, u, v, epsilon)
        u = (u + epsilon * (torch.log(p + 1e-8) - torch.logsumexp(log_pi, dim=-1))) * alpha / (epsilon + alpha)
        log_pi = log_boltzmann_kernel(cost, u, v, epsilon)
        v = (v + epsilon * (torch.log(q + 1e-16) - torch.logsumexp(log_pi, dim=-2))) * beta / (epsilon + beta)
        err = torch.norm(u - u_old, p=2, dim=-1) + torch.norm(v - v_old, p=2, dim=-1)
        gamma = torch.exp(log_pi)
        if err.mean() < thresh:
            break
    return gamma


def entropic_gromov_wasserstein(cost_s, cost_t, mu_s, mu_t, epsilon=1e-2, alpha=0.5, beta=0.5, tol=1e-6, out_iter=100,
                                inner_iter=100, loss_type='L2', uot=False):
    """
    Returns the gromov-wasserstein transport between (C1,mu_s) and (C2,mu_t)
    The function solves the following optimization problem:
    math: GW = arg min_T \sum_{i,j,cross_k,l} L(C1_{i,cross_k},C2_{j,l})*T_{i,j}*T_{cross_k,l}-\epsilon(H(T))
    s.t. GW 1 = mu_s, GW^T 1= mu_t, GW\geq 0
    Where L, loss function to account for the misfit between the similarity matrices, H, entropy
    Returns gamma: shape (bs, ns, nt), coupling between the two spaces that minimizes:
    \sum_{i,j,cross_k,l} L(C1_{i,cross_k},C2_{j,l})*T_{i,j}*T_{cross_k,l}-\epsilon(H(T))
    References: [12] Peyr, Gabriel, Marco Cuturi, and Justin Solomon,
    Gromov-Wasserstein averaging of kernel and distance matrices. ICML 2016.
    """
    gamma = mu_s.unsqueeze(-1) * mu_t.unsqueeze(-2)
    cpt = 0
    err = 1.0
    while err > tol and cpt < out_iter:
        tprev = gamma
        # compute the gradient
        tens = com_gw_cost(cost_s, cost_t, gamma, mu_s, mu_t, loss_type) - epsilon * gamma
        if uot:
            gamma = sinkhorn_uot(tens, mu_s, mu_t, epsilon, alpha, beta, inner_iter)
        else:
            gamma = sinkhorn(tens, mu_s, mu_t, epsilon, max_iter=inner_iter)
        err = torch.norm(gamma - tprev).mean().item()
        cpt += 1

    return gamma


def com_gw_cost(cost_s, cost_t, gamma, mu_s, mu_t, loss_type='L2'):
    bs, m, n = gamma.shape
    if loss_type == 'L2':
        # f1(a) = a^2, f2(b) = b^2, h1(a) = a, h2(b) = 2b
        # cost_st = f1(cost_s)*mu_s*1_nt^T + 1_ns*mu_t^T*f2(cost_t)^T
        # cost = cost_st - h1(cost_s)*gamma*h2(cost_t)^T
        f1_st = torch.matmul(torch.matmul(cost_s ** 2, mu_s.unsqueeze(-1)),  # [bs, ns, 1]
                             torch.ones(bs, n).unsqueeze(-2).to(gamma))
        f2_st = torch.matmul(torch.ones(bs, m).unsqueeze(-1).to(gamma),
                             torch.matmul(mu_t.unsqueeze(-2), torch.transpose(cost_t ** 2, -1, -2)))
        cost_st = f1_st + f2_st
        cost = cost_st - 2 * torch.matmul(torch.matmul(cost_s, gamma), cost_t.transpose(-1, -2))
    else:
        # f1(a) = a*log(a) - a, f2(b) = b, h1(a) = a, h2(b) = log(b)
        # cost_st = f1(cost_s)*mu_s*1_nt^T + 1_ns*mu_t^T*f2(cost_t)^T
        # cost = cost_st - h1(cost_s)*gamma*h2(cost_t)^T
        f1_st = torch.matmul(torch.matmul(cost_s * torch.log(cost_s + 1e-5) - cost_s,
                                          mu_s.unsqueeze(-1)), torch.ones(bs, n).unsqueeze(-2).to(gamma))
        f2_st = torch.matmul(torch.ones(bs, m).unsqueeze(-1).to(gamma),
                             torch.matmul(mu_t.unsqueeze(-2), cost_t.transpose(-1, -2)))
        cost_st = f1_st + f2_st
        cost = cost_st - torch.matmul(torch.matmul(cost_s, gamma), torch.log(cost_t + 1e-5).transpose(-1, -2))
    return cost


def fused_gromov_wasserstein(cost_s, cost_t, cost_st, mu_s, mu_t, epsilon=0.01, eta1=0.0,  eta2=1.0, alpha=0.5,
                             beta=0.5, thresh=1e-3, tol=1e-4, out_iter=5, inner_iter=100,
                             loss_type='L2', uop=False, initial='orig'):
    """
    Learning optimal transport from source to target domain
    """
    # gamma = torch.matmul(mu_s.unsqueeze(-1), mu_t.unsqueeze(-2))
    if initial == 'uot':
        gamma = sinkhorn_uot(cost_t, mu_s, mu_t, epsilon, alpha, beta, thresh, inner_iter)
    elif initial == 'ot':
        gamma = sinkhorn(cost_st, mu_s, mu_t, epsilon, thresh, inner_iter)
    else:
        gamma = torch.matmul(mu_s.unsqueeze(-1), mu_t.unsqueeze(-2))
    cpt = 0
    err = 1.0
    while err > tol and cpt < out_iter:
        tprev = gamma
        cost_gw = com_gw_cost(cost_s, cost_t, gamma, mu_s, mu_t, loss_type)
        cost = eta1 * (cost_gw - epsilon * gamma) + eta2 * cost_st
        if uop:
            gamma = sinkhorn_uot(cost, mu_s, mu_t, epsilon, alpha, beta, thresh, inner_iter)
        else:
            gamma = sinkhorn(cost, mu_s, mu_t, epsilon, thresh, inner_iter)
        err = torch.norm(gamma - tprev).mean().item()
        cpt += 1
    cost_gw = com_gw_cost(cost_s, cost_t, gamma, mu_s, mu_t, loss_type)
    d_gw = (cost_gw * gamma).sum()
    return gamma, d_gw, cost_gw


class FGW(nn.Module):
    def __init__(self, loss_type='L2', out_iter=4, in_iter=4):
        super().__init__()
        self.loss_type = loss_type
        self.out_iter = out_iter
        self.in_iter = in_iter

    def similarity(self, cost_pred, cost_truth, mask=None):
        if mask is None:
            if self.loss_type == 'L2':
                loss = ((cost_pred - cost_truth) ** 2) * torch.exp(-cost_truth)
            else:
                loss = cost_pred * torch.log(cost_pred / (cost_truth + 1e-5) + 1e-5)
        else:
            if self.loss_type == 'L2':
                loss = mask.data * ((cost_pred - cost_truth) ** 2) * torch.exp(-cost_truth)
            else:
                loss = mask.data * (cost_pred * torch.log(cost_pred / (cost_truth + 1e-5)))
        loss = loss.sum()
        return loss

    def forward(self, cost_s, cost_t, cost_st, mu_s, mu_t):
        trans, d_gw, cost = fused_gromov_wasserstein(
            cost_s, cost_t, cost_st, mu_s, mu_t, self.out_iter, self.in_iter)
        return d_gw, cost, trans


if __name__ == '__main__':
    k = 2
    m = 128
    n = 100
    p = torch.ones(k, m) / m
    q = torch.ones(k, n) / n
    x = 2.0 * torch.rand((k, m, 3))
    y = x[:, 0:n, :]
    c1 = torch.cdist(x, x)
    c2 = torch.cdist(y, y)
    c12 = torch.cdist(x, y)
    tran = 2.0 * torch.rand((k, m, n))
    # pi = entropic_gromov_wasserstein(cost_s, cost_t, mu_s, mu_t, epsilon=1e-2, uot=False)
    model = FGW('L2')
    _, _, pi = model(c1, c2, c12, p, q)
    # print(pi.sum(-1).sum(-1))
    value, ids = pi.max(-1)
    print(ids[0])
    print(value[0])
    # print((value[0] > value[0].mean()).float())
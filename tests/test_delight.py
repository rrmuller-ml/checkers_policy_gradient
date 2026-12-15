import torch

from checkers import CheckersEnv, RandomPolicy
from checkers.mlp import MLPPolicyNet
from train import add_returns, compute_loss, play_episode, to_batch


def _batch(net):
    env = CheckersEnv(size=8, obs_mode="board", opponent=RandomPolicy(seed=0))
    steps, _ = play_episode(env, net, seed=0)
    return to_batch(add_returns(steps, 0.99))


def test_delight_gradient_matches_gated_reinforce():
    torch.manual_seed(0)
    net = MLPPolicyNet(size=8, hidden=32)
    batch = _batch(net)
    eta = 0.5

    net.zero_grad()
    compute_loss(net, batch, delight_eta=eta).backward()
    got = [p.grad.clone() for p in net.parameters()]

    # reference: gate computed by hand and held constant
    log_probs = net.distribution(batch["obs"], batch["mask"]).log_prob(batch["actions"])
    gate = torch.sigmoid(-log_probs.detach() * batch["returns"] / eta)
    net.zero_grad()
    (-(gate * batch["returns"] * log_probs).mean()).backward()
    want = [p.grad for p in net.parameters()]

    for g, w in zip(got, want):
        assert torch.allclose(g, w, atol=1e-6)


def test_delight_gate_direction():
    # same surprise: a good action gets gate > 1/2, a bad one < 1/2; zero return -> 1/2
    from train import delight_gate
    lp = torch.log(torch.tensor([0.1, 0.1, 0.1]))
    gate = delight_gate(lp, torch.tensor([1.0, -1.0, 0.0]))
    assert gate[0] > 0.5 > gate[1]
    assert torch.isclose(gate[2], torch.tensor(0.5))


def test_baseline_advantage_used_by_loss_and_gate():
    torch.manual_seed(0)
    net = MLPPolicyNet(size=8, hidden=32)
    batch = _batch(net)
    batch["advantages"] = batch["returns"] - batch["returns"].mean()

    net.zero_grad()
    compute_loss(net, batch, delight_eta=1.0).backward()
    got = [p.grad.clone() for p in net.parameters()]

    log_probs = net.distribution(batch["obs"], batch["mask"]).log_prob(batch["actions"])
    adv = batch["advantages"]
    gate = torch.sigmoid(-log_probs.detach() * adv)
    net.zero_grad()
    (-(gate * adv * log_probs).mean()).backward()
    for g, p in zip(got, net.parameters()):
        assert torch.allclose(g, p.grad, atol=1e-6)

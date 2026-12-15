import json
import os
import sys
import numpy as np
import torch
import torch.nn.functional as F

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "assignment2"))

from cs231n.layers import (
    batchnorm_forward,
    batchnorm_backward,
    batchnorm_backward_alt,
    layernorm_forward,
    layernorm_backward,
    dropout_forward,
    dropout_backward,
    conv_forward_naive,
    conv_backward_naive,
    max_pool_forward_naive,
    max_pool_backward_naive,
    spatial_batchnorm_forward,
    spatial_batchnorm_backward,
    spatial_groupnorm_forward,
    spatial_groupnorm_backward,
)
from cs231n.classifiers.fc_net import FullyConnectedNet
from cs231n.classifiers.cnn import ThreeLayerConvNet
from cs231n.rnn_layers_pytorch import (
    rnn_step_forward,
    rnn_forward,
    word_embedding_forward,
    lstm_step_forward,
    lstm_forward,
)
from cs231n.classifiers.rnn_pytorch import CaptioningRNN
from cs231n.captioning_solver_pytorch import CaptioningSolverPytorch
from cs231n.gradient_check import eval_numerical_gradient, eval_numerical_gradient_array
from cs231n.solver import Solver


def rel_error(x, y):
    return float(np.max(np.abs(x - y) / np.maximum(1e-8, np.abs(x) + np.abs(y))))


def main():
    rng = np.random.default_rng(231)
    np.random.seed(231)
    torch.manual_seed(231)
    results = {}

    # 1. BatchNorm + alt + test mode
    x = rng.standard_normal((8, 6))
    gamma = rng.standard_normal((6,))
    beta = rng.standard_normal((6,))
    dout = rng.standard_normal((8, 6))
    bn_param = {"mode": "train"}
    out, cache = batchnorm_forward(x, gamma, beta, bn_param)
    dx, dgamma, dbeta = batchnorm_backward(dout, cache)
    dx_alt, dgamma_alt, dbeta_alt = batchnorm_backward_alt(dout, cache)
    assert rel_error(dx, dx_alt) < 1e-11
    assert rel_error(dgamma, dgamma_alt) < 1e-11
    assert rel_error(dbeta, dbeta_alt) < 1e-11
    err_bn = max(
        rel_error(dx, eval_numerical_gradient_array(lambda a: batchnorm_forward(a, gamma, beta, {"mode": "train"})[0], x, dout)),
        rel_error(dgamma, eval_numerical_gradient_array(lambda a: batchnorm_forward(x, a, beta, {"mode": "train"})[0], gamma, dout)),
        rel_error(dbeta, eval_numerical_gradient_array(lambda a: batchnorm_forward(x, gamma, a, {"mode": "train"})[0], beta, dout)),
    )
    assert err_bn < 1e-7
    bn_param["mode"] = "test"
    out_test, _ = batchnorm_forward(x, gamma, beta, bn_param)
    assert out_test.shape == x.shape
    results["batchnorm"] = {"grad_err": err_bn, "alt_diff": rel_error(dx, dx_alt)}

    # 2. LayerNorm
    out_ln, cache_ln = layernorm_forward(x, gamma, beta, {})
    dx_ln, dg_ln, db_ln = layernorm_backward(dout, cache_ln)
    err_ln = max(
        rel_error(dx_ln, eval_numerical_gradient_array(lambda a: layernorm_forward(a, gamma, beta, {})[0], x, dout)),
        rel_error(dg_ln, eval_numerical_gradient_array(lambda a: layernorm_forward(x, a, beta, {})[0], gamma, dout)),
        rel_error(db_ln, eval_numerical_gradient_array(lambda a: layernorm_forward(x, gamma, a, {})[0], beta, dout)),
    )
    assert err_ln < 1e-7
    results["layernorm"] = {"grad_err": err_ln}

    # 3. Dropout
    xd = rng.standard_normal((10, 10)) + 5.0
    dout_d = rng.standard_normal((10, 10))
    out_d, cache_d = dropout_forward(xd, {"mode": "train", "p": 0.6, "seed": 42})
    dx_d = dropout_backward(dout_d, cache_d)
    err_do = rel_error(dx_d, eval_numerical_gradient_array(lambda a: dropout_forward(a, {"mode": "train", "p": 0.6, "seed": 42})[0], xd, dout_d))
    assert err_do < 1e-9
    out_dt, _ = dropout_forward(xd, {"mode": "test", "p": 0.6})
    assert np.array_equal(out_dt, xd)
    results["dropout"] = {"grad_err": err_do}

    # 4. FullyConnectedNet with BN, LN, and Dropout
    X_s = rng.standard_normal((6, 10))
    y_s = rng.integers(0, 4, size=6)
    fc_norm_errs = {}
    for norm in ("batchnorm", "layernorm"):
        m = FullyConnectedNet([8, 6], input_dim=10, num_classes=4, normalization=norm, dropout_keep_ratio=0.75, reg=0.2, weight_scale=0.1, dtype=np.float64, seed=7)
        _, grads = m.loss(X_s, y_s)
        max_e = 0.0
        for k in sorted(grads):
            num_g = eval_numerical_gradient(lambda _: m.loss(X_s, y_s)[0], m.params[k], verbose=False)
            max_e = max(max_e, rel_error(grads[k], num_g))
        assert max_e < 1e-5, f"{norm} grad err too high: {max_e}"
        fc_norm_errs[norm] = max_e
    results["fc_net_norm_dropout"] = fc_norm_errs

    # 5. Conv & MaxPool naive + PyTorch cross-check
    xc = rng.standard_normal((2, 3, 6, 6))
    wc = rng.standard_normal((4, 3, 3, 3))
    bc = rng.standard_normal((4,))
    conv_param = {"stride": 2, "pad": 1}
    out_c, cache_c = conv_forward_naive(xc, wc, bc, conv_param)
    torch_c = F.conv2d(torch.tensor(xc), torch.tensor(wc), torch.tensor(bc), stride=2, padding=1).numpy()
    err_c_fwd = rel_error(out_c, torch_c)
    assert err_c_fwd < 1e-12
    dout_c = rng.standard_normal(out_c.shape)
    dxc, dwc, dbc = conv_backward_naive(dout_c, cache_c)
    err_c_bwd = max(
        rel_error(dxc, eval_numerical_gradient_array(lambda a: conv_forward_naive(a, wc, bc, conv_param)[0], xc, dout_c)),
        rel_error(dwc, eval_numerical_gradient_array(lambda a: conv_forward_naive(xc, a, bc, conv_param)[0], wc, dout_c)),
        rel_error(dbc, eval_numerical_gradient_array(lambda a: conv_forward_naive(xc, wc, a, conv_param)[0], bc, dout_c)),
    )
    assert err_c_bwd < 1e-8

    xp = rng.standard_normal((2, 3, 6, 6))
    pool_param = {"pool_height": 2, "pool_width": 2, "stride": 2}
    out_p, cache_p = max_pool_forward_naive(xp, pool_param)
    torch_p = F.max_pool2d(torch.tensor(xp), kernel_size=2, stride=2).numpy()
    assert rel_error(out_p, torch_p) < 1e-12
    dout_p = rng.standard_normal(out_p.shape)
    dxp = max_pool_backward_naive(dout_p, cache_p)
    err_p_bwd = rel_error(dxp, eval_numerical_gradient_array(lambda a: max_pool_forward_naive(a, pool_param)[0], xp, dout_p))
    assert err_p_bwd < 1e-8
    results["conv_pool"] = {"conv_torch_err": err_c_fwd, "conv_bwd_err": err_c_bwd, "pool_bwd_err": err_p_bwd}

    # 6. Spatial BN & Spatial GN
    xsb = rng.standard_normal((2, 4, 3, 3))
    gsb = rng.standard_normal((4,))
    bsb = rng.standard_normal((4,))
    doutsb = rng.standard_normal(xsb.shape)
    _, cachesb = spatial_batchnorm_forward(xsb, gsb, bsb, {"mode": "train"})
    dxsb, dgsb, dbsb = spatial_batchnorm_backward(doutsb, cachesb)
    err_sbn = max(
        rel_error(dxsb, eval_numerical_gradient_array(lambda a: spatial_batchnorm_forward(a, gsb, bsb, {"mode": "train"})[0], xsb, doutsb)),
        rel_error(dgsb, eval_numerical_gradient_array(lambda a: spatial_batchnorm_forward(xsb, a, bsb, {"mode": "train"})[0], gsb, doutsb)),
        rel_error(dbsb, eval_numerical_gradient_array(lambda a: spatial_batchnorm_forward(xsb, gsb, a, {"mode": "train"})[0], bsb, doutsb)),
    )
    assert err_sbn < 1e-7

    ggn = rng.standard_normal((1, 4, 1, 1))
    bgn = rng.standard_normal((1, 4, 1, 1))
    outgn, cachegn = spatial_groupnorm_forward(xsb, ggn, bgn, 2, {})
    torch_gn = F.group_norm(torch.tensor(xsb), 2, torch.tensor(ggn.flatten()), torch.tensor(bgn.flatten()), eps=1e-5).numpy()
    err_sgn_fwd = rel_error(outgn, torch_gn)
    assert err_sgn_fwd < 1e-11
    dxgn, dggn, dbgn = spatial_groupnorm_backward(doutsb, cachegn)
    err_sgn = max(
        rel_error(dxgn, eval_numerical_gradient_array(lambda a: spatial_groupnorm_forward(a, ggn, bgn, 2, {})[0], xsb, doutsb)),
        rel_error(dggn, eval_numerical_gradient_array(lambda a: spatial_groupnorm_forward(xsb, a, bgn, 2, {})[0], ggn, doutsb)),
        rel_error(dbgn, eval_numerical_gradient_array(lambda a: spatial_groupnorm_forward(xsb, ggn, a, 2, {})[0], bgn, doutsb)),
    )
    assert err_sgn < 1e-7
    results["spatial_norm"] = {"sbn_grad_err": err_sbn, "sgn_torch_err": err_sgn_fwd, "sgn_grad_err": err_sgn}

    # 7. ThreeLayerConvNet gradcheck + overfit
    X_img = rng.standard_normal((4, 3, 8, 8))
    y_img = rng.integers(0, 4, size=4)
    cnn = ThreeLayerConvNet(input_dim=(3, 8, 8), num_filters=4, filter_size=3, hidden_dim=8, num_classes=4, reg=0.5, weight_scale=0.1, dtype=np.float64)
    _, grads = cnn.loss(X_img, y_img)
    cnn_errs = {}
    for k in sorted(grads):
        num_g = eval_numerical_gradient(lambda _: cnn.loss(X_img, y_img)[0], cnn.params[k], verbose=False)
        cnn_errs[k] = rel_error(grads[k], num_g)
        assert cnn_errs[k] < 1e-5, f"CNN {k} err={cnn_errs[k]}"
    data_cnn = {"X_train": X_img, "y_train": y_img, "X_val": X_img, "y_val": y_img}
    cnn2 = ThreeLayerConvNet(input_dim=(3, 8, 8), num_filters=8, filter_size=3, hidden_dim=16, num_classes=4, weight_scale=0.1, dtype=np.float64)
    solver = Solver(cnn2, data_cnn, update_rule="adam", optim_config={"learning_rate": 1e-2}, num_epochs=40, batch_size=4, verbose=False)
    solver.train()
    assert solver.best_val_acc == 1.0
    results["three_layer_cnn"] = {"grad_errs": cnn_errs, "overfit_acc": float(solver.best_val_acc)}

    # 8. RNN & LSTM PyTorch layers + CaptioningRNN overfit
    N, T, D, H = 3, 5, 4, 6
    x_seq = torch.randn(N, T, D, dtype=torch.float64)
    h0 = torch.randn(N, H, dtype=torch.float64)
    Wx = torch.randn(D, H, dtype=torch.float64)
    Wh = torch.randn(H, H, dtype=torch.float64)
    b = torch.randn(H, dtype=torch.float64)
    h_rnn = rnn_forward(x_seq, h0, Wx, Wh, b)
    ref_rnn = torch.nn.RNN(D, H, batch_first=True, dtype=torch.float64)
    with torch.no_grad():
        ref_rnn.weight_ih_l0.copy_(Wx.T)
        ref_rnn.weight_hh_l0.copy_(Wh.T)
        ref_rnn.bias_ih_l0.copy_(b)
        ref_rnn.bias_hh_l0.zero_()
    h_ref, _ = ref_rnn(x_seq, h0.unsqueeze(0))
    err_rnn = float((h_rnn - h_ref).abs().max().item())
    assert err_rnn < 1e-12

    Wx_l = torch.randn(D, 4 * H, dtype=torch.float64)
    Wh_l = torch.randn(H, 4 * H, dtype=torch.float64)
    b_l = torch.randn(4 * H, dtype=torch.float64)
    h_lstm = lstm_forward(x_seq, h0, Wx_l, Wh_l, b_l)
    # Note: CS231n gate order is (i, f, o, g), PyTorch gate order is (i, f, g, o)
    perm = torch.cat([torch.arange(0, H), torch.arange(H, 2 * H), torch.arange(3 * H, 4 * H), torch.arange(2 * H, 3 * H)])
    ref_lstm = torch.nn.LSTM(D, H, batch_first=True, dtype=torch.float64)
    with torch.no_grad():
        ref_lstm.weight_ih_l0.copy_(Wx_l[:, perm].T)
        ref_lstm.weight_hh_l0.copy_(Wh_l[:, perm].T)
        ref_lstm.bias_ih_l0.copy_(b_l[perm])
        ref_lstm.bias_hh_l0.zero_()
    h_lref, _ = ref_lstm(x_seq, (h0.unsqueeze(0), torch.zeros(1, N, H, dtype=torch.float64)))
    err_lstm = float((h_lstm - h_lref).abs().max().item())
    assert err_lstm < 1e-12

    word_to_idx = {"<NULL>": 0, "<START>": 1, "<END>": 2, "cat": 3, "dog": 4, "runs": 5, "sits": 6}
    feats = torch.randn(8, 16)
    caps = torch.tensor([[1, 3, 5, 2, 0], [1, 4, 6, 2, 0]] * 4, dtype=torch.long)
    cap_data = {
        "train_features": feats.numpy(),
        "train_captions": caps.numpy(),
        "train_image_idxs": np.arange(8),
        "train_urls": np.array([f"img_{i}" for i in range(8)]),
    }
    cap_losses = {}
    for cell in ("rnn", "lstm"):
        cap_model = CaptioningRNN(word_to_idx, input_dim=16, wordvec_dim=16, hidden_dim=32, cell_type=cell)
        solver_c = CaptioningSolverPytorch(cap_model, cap_data, num_epochs=150, batch_size=8, learning_rate=2e-2, verbose=False)
        solver_c.train()
        sampled = cap_model.sample(feats[:2], max_length=4)
        assert sampled.shape == (2, 4)
        assert solver_c.loss_history[-1] < 0.05
        cap_losses[cell] = {"start_loss": float(solver_c.loss_history[0]), "end_loss": float(solver_c.loss_history[-1])}
    results["rnn_captioning"] = {"rnn_torch_err": err_rnn, "lstm_torch_err": err_lstm, "captioning": cap_losses}

    os.makedirs("results", exist_ok=True)
    with open("results/a2-summary.json", "w", encoding="utf-8") as f:
        json.dump(results, f, indent=2)
    print(json.dumps(results, indent=2))
    print("CS231N_A2_ALL_PASSED")


if __name__ == "__main__":
    main()

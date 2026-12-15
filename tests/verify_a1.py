import json
import os
import sys
import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "assignment1"))

from cs231n.classifiers.k_nearest_neighbor import KNearestNeighbor
from cs231n.classifiers.softmax import softmax_loss_naive, softmax_loss_vectorized
from cs231n.classifiers.linear_classifier import Softmax
from cs231n.classifiers.fc_net import TwoLayerNet, FullyConnectedNet
from cs231n.layers import affine_forward, affine_backward, relu_forward, relu_backward, softmax_loss, svm_loss
from cs231n.optim import sgd, sgd_momentum, rmsprop, adam
from cs231n.gradient_check import eval_numerical_gradient, eval_numerical_gradient_array
from cs231n.solver import Solver


def rel_error(x, y):
    return float(np.max(np.abs(x - y) / np.maximum(1e-8, np.abs(x) + np.abs(y))))


def main():
    rng = np.random.default_rng(231)
    np.random.seed(231)
    results = {}

    # 1. KNN
    X_tr = rng.standard_normal((60, 12))
    y_tr = rng.integers(0, 4, size=60)
    X_te = rng.standard_normal((15, 12))
    knn = KNearestNeighbor()
    knn.train(X_tr, y_tr)
    d2 = knn.compute_distances_two_loops(X_te)
    d1 = knn.compute_distances_one_loop(X_te)
    d0 = knn.compute_distances_no_loops(X_te)
    err_1 = float(np.linalg.norm(d2 - d1))
    err_0 = float(np.linalg.norm(d2 - d0))
    assert err_1 < 1e-10 and err_0 < 1e-10
    # Tie breaking check (smaller label wins)
    knn_tie = KNearestNeighbor()
    knn_tie.train(np.zeros((4, 2)), np.array([2, 1, 2, 1]))
    tie_pred = knn_tie.predict_labels(np.array([[1.0, 1.0, 2.0, 2.0]]), k=2)
    assert int(tie_pred[0]) == 1
    # Cluster separability check
    centers = np.eye(4) * 5.0
    Xc_tr = np.vstack([centers[i] + 0.1 * rng.standard_normal((20, 4)) for i in range(4)])
    yc_tr = np.repeat(np.arange(4), 20)
    Xc_te = np.vstack([centers[i] + 0.1 * rng.standard_normal((10, 4)) for i in range(4)])
    yc_te = np.repeat(np.arange(4), 10)
    knn.train(Xc_tr, yc_tr)
    knn_acc = float(np.mean(knn.predict(Xc_te, k=3) == yc_te))
    assert knn_acc == 1.0
    results["knn"] = {"diff_1loop": err_1, "diff_0loop": err_0, "cluster_acc": knn_acc, "tie_break_ok": True}

    # 2. Softmax classifier
    W = rng.standard_normal((16, 5)) * 0.01
    X = rng.standard_normal((40, 16))
    y = rng.integers(0, 5, size=40)
    loss_n, dW_n = softmax_loss_naive(W, X, y, 0.5)
    loss_v, dW_v = softmax_loss_vectorized(W, X, y, 0.5)
    assert abs(loss_n - loss_v) < 1e-12
    assert rel_error(dW_n, dW_v) < 1e-12
    num_dW = eval_numerical_gradient(lambda w: softmax_loss_vectorized(w, X, y, 0.5)[0], W, verbose=False)
    softmax_grad_err = rel_error(dW_v, num_dW)
    assert softmax_grad_err < 1e-7
    clf = Softmax()
    loss_hist = clf.train(Xc_tr, yc_tr, learning_rate=1e-1, reg=1e-3, num_iters=300, batch_size=32)
    sm_acc = float(np.mean(clf.predict(Xc_te) == yc_te))
    assert sm_acc == 1.0 and loss_hist[-1] < loss_hist[0]
    results["softmax"] = {"grad_rel_err": softmax_grad_err, "final_loss": float(loss_hist[-1]), "cluster_acc": sm_acc}

    # 3. Core layers gradcheck
    x = rng.standard_normal((5, 3, 4))
    w = rng.standard_normal((12, 6))
    b = rng.standard_normal((6,))
    dout = rng.standard_normal((5, 6))
    out, cache = affine_forward(x, w, b)
    dx, dw, db = affine_backward(dout, cache)
    err_aff = max(
        rel_error(dx, eval_numerical_gradient_array(lambda a: affine_forward(a, w, b)[0], x, dout)),
        rel_error(dw, eval_numerical_gradient_array(lambda a: affine_forward(x, a, b)[0], w, dout)),
        rel_error(db, eval_numerical_gradient_array(lambda a: affine_forward(x, w, a)[0], b, dout)),
    )
    assert err_aff < 1e-8

    xr = rng.standard_normal((4, 5))
    xr[np.abs(xr) < 0.05] = 0.2
    doutr = rng.standard_normal((4, 5))
    _, rcache = relu_forward(xr)
    dxr = relu_backward(doutr, rcache)
    err_relu = rel_error(dxr, eval_numerical_gradient_array(lambda a: relu_forward(a)[0], xr, doutr))
    assert err_relu < 1e-10

    xs = rng.standard_normal((10, 5))
    ys = rng.integers(0, 5, size=10)
    _, dxs = softmax_loss(xs, ys)
    err_sml = rel_error(dxs, eval_numerical_gradient(lambda a: softmax_loss(a, ys)[0], xs, verbose=False))
    assert err_sml < 1e-8

    _, dxsvm = svm_loss(xs, ys)
    err_svm = rel_error(dxsvm, eval_numerical_gradient(lambda a: svm_loss(a, ys)[0], xs, verbose=False))
    assert err_svm < 1e-7
    results["layers"] = {"affine": err_aff, "relu": err_relu, "softmax_loss": err_sml, "svm_loss": err_svm}

    # 4. Optimizers convergence on f(w) = 0.5 * ||w - target||^2
    target = np.array([3.0, -2.0, 1.5])
    opt_errs = {}
    for name, fn, lr in [("sgd", sgd, 0.1), ("sgd_momentum", sgd_momentum, 0.05), ("rmsprop", rmsprop, 0.1), ("adam", adam, 0.1)]:
        w0 = np.zeros(3)
        cfg = {"learning_rate": lr}
        for _ in range(300):
            w0, cfg = fn(w0, w0 - target, cfg)
        err = float(np.linalg.norm(w0 - target))
        assert err < 1e-3, f"{name} failed to converge: {err}"
        opt_errs[name] = err
    results["optimizers"] = opt_errs

    # 5. TwoLayerNet & FullyConnectedNet gradcheck + Solver overfitting
    X_small = rng.standard_normal((6, 3, 2, 2))
    y_small = rng.integers(0, 4, size=6)
    tln = TwoLayerNet(input_dim=12, hidden_dim=9, num_classes=4, weight_scale=1.0, reg=0.3)
    loss, grads = tln.loss(X_small, y_small)
    tln_errs = {}
    for k in sorted(grads):
        num_g = eval_numerical_gradient(lambda _: tln.loss(X_small, y_small)[0], tln.params[k], verbose=False)
        tln_errs[k] = rel_error(grads[k], num_g)
        assert tln_errs[k] < 1e-5, f"TwoLayerNet {k} err={tln_errs[k]}"
    results["two_layer_net_grad"] = tln_errs

    fcn = FullyConnectedNet([10, 8], input_dim=12, num_classes=4, reg=0.5, weight_scale=1.0, dtype=np.float64)
    _, grads = fcn.loss(X_small, y_small)
    fcn_errs = {}
    for k in sorted(grads):
        num_g = eval_numerical_gradient(lambda _: fcn.loss(X_small, y_small)[0], fcn.params[k], verbose=False)
        fcn_errs[k] = rel_error(grads[k], num_g)
        assert fcn_errs[k] < 1e-5, f"FullyConnectedNet {k} err={fcn_errs[k]}"
    results["fc_net_grad"] = fcn_errs

    # Solver overfit test
    X_ov = rng.standard_normal((32, 16))
    y_ov = rng.integers(0, 4, size=32)
    data = {"X_train": X_ov, "y_train": y_ov, "X_val": X_ov, "y_val": y_ov}
    model = FullyConnectedNet([32, 16], input_dim=16, num_classes=4, weight_scale=5e-2, dtype=np.float64)
    solver = Solver(model, data, update_rule="adam", optim_config={"learning_rate": 1e-2}, num_epochs=40, batch_size=16, verbose=False)
    solver.train()
    assert solver.best_val_acc == 1.0
    results["solver_overfit_acc"] = float(solver.best_val_acc)

    os.makedirs("results", exist_ok=True)
    with open("results/a1-summary.json", "w", encoding="utf-8") as f:
        json.dump(results, f, indent=2)
    print(json.dumps(results, indent=2))
    print("CS231N_A1_ALL_PASSED")


if __name__ == "__main__":
    main()

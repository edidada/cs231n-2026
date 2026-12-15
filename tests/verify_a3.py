import json
import os
import sys
import types
import numpy as np
import torch
import torch.nn as nn
from PIL import Image

A3_DIR = os.path.join(os.path.dirname(__file__), "..", "assignment3")
sys.path.insert(0, A3_DIR)

from cs231n.transformer_layers import (
    PositionalEncoding,
    MultiHeadAttention,
    PatchEmbedding,
    TransformerDecoderLayer,
    TransformerEncoderLayer,
)
from cs231n.classifiers.transformer import CaptioningTransformer, VisionTransformer
from cs231n.gaussian_diffusion import GaussianDiffusion
from cs231n.unet import Unet
from cs231n.simclr.contrastive_loss import (
    sim,
    simclr_loss_naive,
    sim_positive_pairs,
    compute_sim_matrix,
    simclr_loss_vectorized,
)
from cs231n.simclr.data_utils import compute_train_transform, CIFAR10Pair
from cs231n.simclr.model import Model as SimCLRModel


def rel_error(x, y):
    return float(np.max(np.abs(x - y) / np.maximum(1e-8, np.abs(x) + np.abs(y))))


def main():
    results = {}

    # 1. Official Transformer notebook checks (MultiHeadAttention, PositionalEncoding, PatchEmbedding)
    torch.manual_seed(231)
    attn = MultiHeadAttention(8, num_heads=2)
    attn.eval()
    data = torch.randn(1, 3, 8)
    self_attn_output = attn(query=data, key=data, value=data)
    mask = torch.randn(3, 3) < 0.5
    masked_self_attn_output = attn(query=data, key=data, value=data, attn_mask=mask)
    other_data = torch.randn(1, 3, 8)
    attn_output = attn(query=data, key=other_data, value=other_data)

    exp_self = np.asarray([[
        [-0.1030, 0.2090, 0.7481, -0.4116, -0.2772, 0.2357, -0.2740, -0.2798],
        [-0.1794, 0.1637, 0.6930, -0.3435, -0.2300, 0.2457, -0.2504, -0.2323],
        [-0.1861, 0.1567, 0.6677, -0.3078, -0.2731, 0.2302, -0.2714, -0.2082],
    ]])
    exp_masked = np.asarray([[
        [-0.1209, 0.1806, 0.8056, -0.4654, -0.2262, 0.2552, -0.2544, -0.2812],
        [-0.2374, 0.1183, 0.7423, -0.3777, -0.1460, 0.2716, -0.2213, -0.2077],
        [-0.0851, 0.2423, 0.7941, -0.3778, -0.4924, 0.1512, -0.4241, -0.1740],
    ]])
    exp_cross = np.asarray([[
        [-0.1965, 0.0702, 0.5227, -0.1388, -0.3530, 0.2163, -0.2643, -0.1902],
        [-0.3592, -0.0899, 0.5836, 0.0029, -0.3643, 0.2667, -0.1973, -0.1698],
        [-0.3795, 0.0433, 0.5634, -0.0749, -0.4379, 0.2714, -0.2207, -0.1980],
    ]])
    err_mha_self = rel_error(exp_self, self_attn_output.detach().numpy())
    err_mha_masked = rel_error(exp_masked, masked_self_attn_output.detach().numpy())
    err_mha_cross = rel_error(exp_cross, attn_output.detach().numpy())
    assert err_mha_self < 7e-3 and err_mha_masked < 7e-3 and err_mha_cross < 7e-3

    torch.manual_seed(231)
    pe_in = torch.randn(1, 2, 6)
    pe = PositionalEncoding(6)
    pe.eval()
    pe_out = pe(pe_in)
    exp_pe = np.asarray([[[-1.1106, 1.0014, 1.5280, -0.0778, -0.6964, 1.1455],
                          [0.8125, -0.4303, 0.4981, 0.7320, 1.1380, 1.5331]]])
    err_pe = rel_error(exp_pe, pe_out.detach().numpy())
    assert err_pe < 1e-3

    torch.manual_seed(231)
    np.random.seed(231)
    pe_layer = PatchEmbedding(img_size=16, patch_size=8, embed_dim=8)
    x_patch = torch.randn(2, 3, 16, 16)
    patch_out = pe_layer(x_patch)
    exp_patch = np.asarray([
        [[-0.6312704, 0.02531429, 0.6112642, -0.49089882, 0.01412961, -0.6959372, -0.32862484, -0.45402682],
         [0.18816411, -0.08142513, -0.9829535, -0.23975623, -0.23109074, 0.97950286, -0.40997326, 0.7457837],
         [0.01810865, 0.15780598, -0.91804236, 0.36185235, 0.8379501, 1.0191797, -0.29667392, 0.20322265],
         [-0.18697818, -0.45137224, -0.40339014, -1.4381214, -0.43450755, 0.7651071, -0.83683825, -0.16360264]],
        [[-0.39786366, 0.16201034, -0.19008337, -1.0602452, -0.28693503, 0.09791763, 0.26614824, 0.41781986],
         [0.35146567, -0.4469593, -0.1841726, 0.45757473, -0.61304873, -0.29104248, -0.16124889, -0.14987172],
         [-0.2996967, 0.27353522, -0.09929767, 0.01973832, -1.2312065, -0.6374332, -0.22963578, 0.55696607],
         [-0.93818814, 0.02465284, -0.21117875, 1.1860403, -0.06137538, -0.21062079, -0.094347, 0.50032747]],
    ])
    err_patch = rel_error(exp_patch, patch_out.detach().numpy())
    assert err_patch < 1e-4

    # CaptioningTransformer causal mask & overfit + VisionTransformer overfit
    word_to_idx = {"<NULL>": 0, "<START>": 1, "<END>": 2, "a": 3, "b": 4, "c": 5}
    ct = CaptioningTransformer(word_to_idx, input_dim=16, wordvec_dim=16, num_heads=2, num_layers=1)
    ct.eval()
    f_in = torch.randn(2, 16)
    c1 = torch.tensor([[1, 3, 4, 5], [1, 4, 3, 5]])
    c2 = c1.clone()
    c2[:, 3] = 2  # change last token; earlier logits must not change
    out1 = ct(f_in, c1)
    out2 = ct(f_in, c2)
    causal_diff = float((out1[:, :3, :] - out2[:, :3, :]).abs().max().item())
    assert causal_diff < 1e-6
    sampled = ct.sample(f_in.numpy(), max_length=4)
    assert sampled.shape == (2, 4)

    vit = VisionTransformer(img_size=16, patch_size=4, in_channels=3, embed_dim=32, num_layers=2, num_heads=4, dim_feedforward=64, num_classes=4, dropout=0.0)
    x_vit = torch.randn(8, 3, 16, 16)
    y_vit = torch.tensor([0, 1, 2, 3, 0, 1, 2, 3])
    opt_v = torch.optim.Adam(vit.parameters(), lr=5e-3)
    for _ in range(60):
        opt_v.zero_grad()
        loss_v = nn.functional.cross_entropy(vit(x_vit), y_vit)
        loss_v.backward()
        opt_v.step()
    vit_acc = float((vit(x_vit).argmax(dim=1) == y_vit).float().mean().item())
    assert vit_acc == 1.0
    results["transformer"] = {
        "mha_self_err": err_mha_self,
        "mha_masked_err": err_mha_masked,
        "mha_cross_err": err_mha_cross,
        "pe_err": err_pe,
        "patch_embed_err": err_patch,
        "causal_diff": causal_diff,
        "vit_overfit_acc": vit_acc,
    }

    # 2. DDPM + UNet + CFG
    unet = Unet(dim=16, condition_dim=8, dim_mults=(1, 2), channels=3, uncond_prob=0.2)
    ddpm = GaussianDiffusion(unet, image_size=16, timesteps=12, objective="pred_noise", beta_schedule="cosine")
    x0 = torch.rand(2, 3, 16, 16)
    x0_norm = ddpm.normalize(x0)
    t_test = torch.tensor([2, 8], dtype=torch.long)
    eps = torch.randn_like(x0_norm)
    x_t = ddpm.q_sample(x0_norm, t_test, eps)
    rec_x0 = ddpm.predict_start_from_noise(x_t, t_test, eps)
    rec_eps = ddpm.predict_noise_from_start(x_t, t_test, x0_norm)
    err_rec_x0 = float((rec_x0 - x0_norm).abs().max().item())
    err_rec_eps = float((rec_eps - eps).abs().max().item())
    assert err_rec_x0 < 1e-5 and err_rec_eps < 1e-5

    unet.eval()
    cond = torch.randn(2, 8)
    cond_out = unet(x_t, t_test, {"text_emb": cond})
    uncond_out = unet(x_t, t_test, {"text_emb": None})
    cfg_out = unet(x_t, t_test, {"text_emb": cond, "cfg_scale": 2.5})
    cfg_err = float((cfg_out - (3.5 * cond_out - 2.5 * uncond_out)).abs().max().item())
    assert cfg_err < 1e-5

    unet.train()
    opt_d = torch.optim.Adam(unet.parameters(), lr=1e-3)
    loss_start = float(ddpm.p_losses(x0, {"text_emb": cond}).item())
    for _ in range(10):
        opt_d.zero_grad()
        l = ddpm.p_losses(x0, {"text_emb": cond})
        l.backward()
        opt_d.step()
    unet.eval()
    samples = ddpm.sample(batch_size=2, model_kwargs={"text_emb": cond})
    assert samples.shape == (2, 3, 16, 16) and torch.isfinite(samples).all()
    results["ddpm"] = {
        "roundtrip_x0_err": err_rec_x0,
        "roundtrip_eps_err": err_rec_eps,
        "cfg_eq6_err": cfg_err,
        "initial_loss": loss_start,
        "sample_shape": list(samples.shape),
    }

    # 3. SimCLR official sanity check key
    answers = torch.load(os.path.join(A3_DIR, "simclr_sanity_check.key"), map_location="cpu", weights_only=False)
    left, right = answers["left"], answers["right"]
    simclr_errs = {}
    for tau_str, tau_val in [("5.0", 5.0), ("1.0", 1.0)]:
        naive_l = simclr_loss_naive(left, right, tau_val).item()
        vec_l = simclr_loss_vectorized(left, right, tau_val, device=left.device).item()
        en = rel_error(answers["loss"][tau_str], naive_l)
        ev = rel_error(answers["loss"][tau_str], vec_l)
        assert en < 1e-6 and ev < 1e-6
        simclr_errs[f"naive_tau_{tau_str}"] = en
        simclr_errs[f"vec_tau_{tau_str}"] = ev
    tfm = compute_train_transform(seed=123456)
    dummy_img = Image.fromarray(np.random.randint(0, 255, (32, 32, 3), dtype=np.uint8))
    aug1, aug2 = tfm(dummy_img), tfm(dummy_img)
    assert aug1.shape == (3, 32, 32) and aug2.shape == (3, 32, 32)
    simclr_model = SimCLRModel(feature_dim=32)
    _, z1 = simclr_model(torch.stack([aug1, aug2]))
    _, z2 = simclr_model(torch.stack([aug2, aug1]))
    l_sc = simclr_loss_vectorized(z1, z2, 0.5, device="cpu")
    l_sc.backward()
    results["simclr"] = {"sanity_key_errs": simclr_errs, "model_loss": float(l_sc.item())}

    # 4. CLIP & DINO (with lightweight stubs if tensorflow/clip not installed on CPU runner)
    for mod_name in ["tensorflow", "tensorflow.python", "tensorflow.python.framework", "tensorflow.python.framework.ops", "tensorflow_datasets", "clip"]:
        if mod_name not in sys.modules:
            sys.modules[mod_name] = types.ModuleType(mod_name)
    sys.modules["tensorflow.python.framework.ops"].device_v2 = None

    def _mock_tokenize(texts):
        return torch.tensor([[i] for i in range(len(texts))], dtype=torch.long)

    sys.modules["clip"].tokenize = _mock_tokenize

    from cs231n.clip_dino import (
        get_similarity_no_loop,
        clip_zero_shot_classifier,
        CLIPImageRetriever,
        DINOSegmentation,
        compute_iou,
    )

    tf = torch.randn(5, 16)
    imf = torch.randn(7, 16)
    sim_mat = get_similarity_no_loop(tf, imf)
    sim_ref = torch.zeros(5, 7)
    for i in range(5):
        for j in range(7):
            sim_ref[i, j] = torch.dot(tf[i], imf[j]) / (tf[i].norm() * imf[j].norm())
    err_clip_sim = float((sim_mat - sim_ref).abs().max().item())
    assert err_clip_sim < 1e-6

    class MockCLIP(nn.Module):
        def encode_text(self, tokens):
            # 3 canonical unit vectors for class indices 0, 1, 2
            basis = torch.eye(3)
            return basis[tokens.squeeze(-1) % 3]

        def encode_image(self, imgs):
            # imgs shape (B, 3) -> mean RGB channel selects dominant class
            return imgs.mean(dim=(-1, -2))

    mock_clip = MockCLIP()
    preprocess = lambda pil_img: torch.from_numpy(np.array(pil_img)).float().permute(2, 0, 1) / 255.0
    red = np.zeros((8, 8, 3), dtype=np.uint8); red[:, :, 0] = 255
    green = np.zeros((8, 8, 3), dtype=np.uint8); green[:, :, 1] = 255
    blue = np.zeros((8, 8, 3), dtype=np.uint8); blue[:, :, 2] = 255
    preds = clip_zero_shot_classifier(mock_clip, preprocess, [red, green, blue], ["red", "green", "blue"], torch.device("cpu"))
    assert preds == ["red", "green", "blue"]
    retriever = CLIPImageRetriever(mock_clip, preprocess, [red, green, blue], torch.device("cpu"))
    top2 = retriever.retrieve("red", k=2)
    assert top2[0] == 0 and len(top2) == 2

    # DINO segmentation training & IoU check
    torch.manual_seed(231)
    centers = torch.eye(3, 32) * 3.0
    X_dino = torch.cat([centers[c] + 0.1 * torch.randn(30, 32) for c in range(3)], dim=0)
    Y_dino = torch.cat([torch.full((30,), c, dtype=torch.long) for c in range(3)], dim=0)
    dino_seg = DINOSegmentation(torch.device("cpu"), num_classes=3, inp_dim=32)
    dino_seg.train(X_dino, Y_dino, num_iters=150)
    pred_dino = dino_seg.inference(X_dino)
    iou = float(compute_iou(pred_dino, Y_dino, num_classes=3).item())
    assert iou > 0.99
    results["clip_dino"] = {"sim_err": err_clip_sim, "zero_shot_preds": preds, "retrieve_top2": top2, "dino_iou": iou}

    os.makedirs("results", exist_ok=True)
    with open("results/a3-summary.json", "w", encoding="utf-8") as f:
        json.dump(results, f, indent=2)
    print(json.dumps(results, indent=2))
    print("CS231N_A3_ALL_PASSED")


if __name__ == "__main__":
    main()

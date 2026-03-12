import torch
import os
import warnings
warnings.filterwarnings("ignore")

from models import build_model


# =========================================================
#  Wrapper P2PNet agar ONNX TIDAK return dict
# =========================================================
class P2PNetONNX(torch.nn.Module):
    def __init__(self, model):
        super().__init__()
        self.model = model

    def forward(self, x):
        outputs = self.model(x)
        # ONNX WAJIB tensor, bukan dict
        pred_logits = outputs["pred_logits"]
        pred_points = outputs["pred_points"]
        return pred_logits, pred_points


# =========================================================
#  Utility: hapus prefix "module." (DDP training)
# =========================================================
def strip_module_prefix(state_dict):
    new_state = {}
    for k, v in state_dict.items():
        if k.startswith("module."):
            k = k.replace("module.", "")
        new_state[k] = v
    return new_state


# =========================================================
#  MAIN
# =========================================================
def main():

    # ======================
    #  FORCE CPU (WAJIB)
    # ======================
    os.environ["CUDA_VISIBLE_DEVICES"] = ""
    device = torch.device("cpu")

    # ======================
    #  Arg dummy (HARUS SAMA dgn test.py)
    # ======================
    class Args:
        backbone = "vgg16_bn"
        row = 2
        line = 2
        threshold = 0.5
        gpu_id = 0

    args = Args()

    # ======================
    #  BUILD MODEL
    # ======================
    print("▶ Building model...")
    model = build_model(args)
    model.to(device)
    model.eval()

    # ======================
    #  LOAD WEIGHTS
    # ======================
    print("▶ Loading checkpoint...")
    ckpt = torch.load("best_mae.pth", map_location="cpu")
    model.load_state_dict(strip_module_prefix(ckpt["model"]), strict=False)

    # ======================
    #  WRAP MODEL
    # ======================
    onnx_model = P2PNetONNX(model)
    onnx_model.to(device)
    onnx_model.eval()

    # ======================
    #  DUMMY INPUT
    #  (kelipatan 128 sesuai test.py)
    # ======================
    H, W = 640, 640
    dummy = torch.randn(1, 3, H, W, device=device)

    # ======================
    #  EXPORT ONNX
    # ======================
    print("▶ Exporting ONNX...")
    torch.onnx.export(
        onnx_model,
        dummy,
        "p2pnet.onnx",
        opset_version=17,
        do_constant_folding=True,
        input_names=["images"],
        output_names=["pred_logits", "pred_points"],
        dynamic_axes={
            "images": {0: "batch"},
            "pred_logits": {0: "batch"},
            "pred_points": {0: "batch"},
        },
        export_params=True,
    )

    print("✅ SUCCESS: p2pnet.onnx generated")


# =========================================================
#  ENTRY
# =========================================================
if __name__ == "__main__":
    main()

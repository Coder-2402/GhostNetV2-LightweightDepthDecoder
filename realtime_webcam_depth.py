import os
import time
import argparse
import cv2
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F


# =====================================================================
# 1. DEFINISI ARSITEKTUR GHOSTNETV2 + DFC ATTENTION + LITE-ASPP (0.338M)
#    (Identik dengan notebook GhostNetFinal.ipynb)
# =====================================================================

class DFCAttention(nn.Module):
    def __init__(self, channels, use_bn=True):
        super().__init__()
        self.use_bn = use_bn
        self.avg_pool = nn.AdaptiveAvgPool2d((None, None))
        self.conv_h = nn.Conv2d(channels, channels, kernel_size=(1, 5), padding=(0, 2), groups=channels, bias=not use_bn)
        self.conv_v = nn.Conv2d(channels, channels, kernel_size=(5, 1), padding=(2, 0), groups=channels, bias=not use_bn)
        if use_bn:
            self.bn_h = nn.BatchNorm2d(channels)
            self.bn_v = nn.BatchNorm2d(channels)
        self.sigmoid = nn.Sigmoid()

    def forward(self, x):
        attn = self.avg_pool(x)
        attn = self.bn_h(self.conv_h(attn)) if self.use_bn else self.conv_h(attn)
        attn = self.bn_v(self.conv_v(attn)) if self.use_bn else self.conv_v(attn)
        return x * self.sigmoid(attn)


class GhostModule(nn.Module):
    def __init__(self, in_channels, out_channels, use_dfc=True, use_bn=True):
        super().__init__()
        init_channels = out_channels // 2
        if use_bn:
            self.primary_conv = nn.Sequential(
                nn.Conv2d(in_channels, init_channels, kernel_size=1, bias=False),
                nn.BatchNorm2d(init_channels),
                nn.ReLU(inplace=True)
            )
            self.cheap_operation = nn.Sequential(
                nn.Conv2d(init_channels, init_channels, kernel_size=3, padding=1, groups=init_channels, bias=False),
                nn.BatchNorm2d(init_channels),
                nn.ReLU(inplace=True)
            )
        else:
            self.primary_conv = nn.Sequential(
                nn.Conv2d(in_channels, init_channels, kernel_size=1, bias=False),
                nn.ReLU(inplace=True)
            )
            self.cheap_operation = nn.Sequential(
                nn.Conv2d(init_channels, init_channels, kernel_size=3, padding=1, groups=init_channels, bias=False),
                nn.ReLU(inplace=True)
            )
        self.dfc = DFCAttention(out_channels, use_bn=use_bn) if use_dfc else nn.Identity()

    def forward(self, x):
        x1 = self.primary_conv(x)
        x2 = self.cheap_operation(x1)
        return self.dfc(torch.cat([x1, x2], dim=1))


class GhostNetV2Backbone(nn.Module):
    def __init__(self, use_dfc=True, use_bn=True):
        super().__init__()
        if use_bn:
            self.stage1 = nn.Sequential(
                nn.Conv2d(3, 16, kernel_size=3, stride=2, padding=1, bias=False),
                nn.BatchNorm2d(16),
                nn.ReLU(inplace=True),
                GhostModule(16, 32, use_dfc=use_dfc, use_bn=True)
            )
        else:
            self.stage1 = nn.Sequential(
                nn.Conv2d(3, 16, kernel_size=3, stride=2, padding=1, bias=False),
                nn.ReLU(inplace=True),
                GhostModule(16, 32, use_dfc=use_dfc, use_bn=False)
            )
        self.stage2 = nn.Sequential(
            nn.MaxPool2d(2),
            GhostModule(32, 64, use_dfc=use_dfc, use_bn=use_bn)
        )
        self.stage3 = nn.Sequential(
            nn.MaxPool2d(2),
            GhostModule(64, 128, use_dfc=use_dfc, use_bn=use_bn)
        )

    def forward(self, x):
        f1 = self.stage1(x)
        f2 = self.stage2(f1)
        f3 = self.stage3(f2)
        return f1, f2, f3


class LiteASPP(nn.Module):
    def __init__(self, in_ch, out_ch):
        super().__init__()
        self.b1 = nn.Sequential(
            nn.Conv2d(in_ch, out_ch, 1, bias=False),
            nn.BatchNorm2d(out_ch),
            nn.ReLU(inplace=True)
        )
        self.b2 = nn.Sequential(
            nn.Conv2d(in_ch, out_ch, 3, padding=2, dilation=2, bias=False),
            nn.BatchNorm2d(out_ch),
            nn.ReLU(inplace=True)
        )
        self.b3 = nn.Sequential(
            nn.AdaptiveAvgPool2d(1),
            nn.Conv2d(in_ch, out_ch, 1, bias=False),
            nn.ReLU(inplace=True)
        )
        self.project = nn.Sequential(
            nn.Conv2d(out_ch * 3, out_ch, 1, bias=False),
            nn.BatchNorm2d(out_ch),
            nn.ReLU(inplace=True)
        )

    def forward(self, x):
        size = x.shape[-2:]
        feat3 = F.interpolate(self.b3(x), size=size, mode="bilinear", align_corners=False)
        return self.project(torch.cat([self.b1(x), self.b2(x), feat3], dim=1))


class LightweightDepthDecoder(nn.Module):
    def __init__(self, use_bn=True):
        super().__init__()
        if use_bn:
            self.up3 = nn.Sequential(
                nn.Conv2d(128, 64, kernel_size=3, padding=1, bias=False),
                nn.BatchNorm2d(64),
                nn.ReLU(inplace=True)
            )
            self.up2 = nn.Sequential(
                nn.Conv2d(64, 32, kernel_size=3, padding=1, bias=False),
                nn.BatchNorm2d(32),
                nn.ReLU(inplace=True)
            )
            self.head = nn.Sequential(
                nn.Conv2d(32, 16, kernel_size=3, padding=1, bias=False),
                nn.BatchNorm2d(16),
                nn.ReLU(inplace=True),
                nn.Conv2d(16, 1, kernel_size=1),
                nn.ReLU()
            )
        else:
            self.up3 = nn.Sequential(
                nn.Conv2d(128, 64, kernel_size=3, padding=1),
                nn.ReLU(inplace=True)
            )
            self.up2 = nn.Sequential(
                nn.Conv2d(64, 32, kernel_size=3, padding=1),
                nn.ReLU(inplace=True)
            )
            self.head = nn.Sequential(
                nn.Conv2d(32, 16, kernel_size=3, padding=1),
                nn.ReLU(inplace=True),
                nn.Conv2d(16, 1, kernel_size=1),
                nn.ReLU()
            )

    def forward(self, f1, f2, f3):
        x = F.interpolate(f3, scale_factor=2, mode="bilinear", align_corners=False)
        x = self.up3(x) + f2
        x = F.interpolate(x, scale_factor=2, mode="bilinear", align_corners=False)
        x = self.up2(x) + f1
        x = F.interpolate(x, scale_factor=2, mode="bilinear", align_corners=False)
        return self.head(x)


class GhostNetV2Depth(nn.Module):
    def __init__(self, use_dfc=True, use_aspp=True, use_bn=True):
        super().__init__()
        self.backbone = GhostNetV2Backbone(use_dfc=use_dfc, use_bn=use_bn)
        self.aspp = LiteASPP(128, 128) if use_aspp else nn.Identity()
        self.decoder = LightweightDepthDecoder(use_bn=use_bn)

    def forward(self, x):
        f1, f2, f3 = self.backbone(x)
        f3 = self.aspp(f3)
        return self.decoder(f1, f2, f3)


# =====================================================================
# 2. JALUR 1: FAST 3-CHANNEL COLOR GUIDED UPSAMPLING (FULL-RES)
#    Murni berbasis warna RGB asli kamera, tanpa Ground Truth/heuristik
# =====================================================================

def fast_color_guided_upsampling(frame_bgr_u8, depth_small_f32, radius=10, eps=2e-4, subsample=2):
    """
    Fast 3-Channel Color Guided Upsampling (He & Sun, 2015) pada resolusi penuh kamera.
    Menyelaraskan tepi peta kedalaman ke kontur warna BGR asli secara real-time.
    """
    H, W = frame_bgr_u8.shape[:2]
    I_full = frame_bgr_u8.astype(np.float32) * (1.0 / 255.0)

    if subsample > 1:
        hs, ws = max(16, H // subsample), max(16, W // subsample)
        I = cv2.resize(I_full, (ws, hs), interpolation=cv2.INTER_LINEAR)
        p = cv2.resize(depth_small_f32.astype(np.float32), (ws, hs), interpolation=cv2.INTER_LINEAR)
        r = max(1, radius // subsample)
    else:
        I = I_full
        p = cv2.resize(depth_small_f32.astype(np.float32), (W, H), interpolation=cv2.INTER_LINEAR)
        r = radius

    ksize = (2 * r + 1, 2 * r + 1)
    def box(x):
        return cv2.boxFilter(x, cv2.CV_32F, ksize, borderType=cv2.BORDER_REFLECT_101)

    I0, I1, I2 = I[:, :, 0], I[:, :, 1], I[:, :, 2]
    m0, m1, m2 = box(I0), box(I1), box(I2)
    mp = box(p)

    c0 = box(I0 * p) - m0 * mp
    c1 = box(I1 * p) - m1 * mp
    c2 = box(I2 * p) - m2 * mp

    v00 = box(I0 * I0) - m0 * m0 + eps
    v01 = box(I0 * I1) - m0 * m1
    v02 = box(I0 * I2) - m0 * m2
    v11 = box(I1 * I1) - m1 * m1 + eps
    v12 = box(I1 * I2) - m1 * m2
    v22 = box(I2 * I2) - m2 * m2 + eps

    inv00 = v11 * v22 - v12 * v12
    inv01 = v12 * v02 - v01 * v22
    inv02 = v01 * v12 - v11 * v02
    inv11 = v00 * v22 - v02 * v02
    inv12 = v01 * v02 - v00 * v12
    inv22 = v00 * v11 - v01 * v01

    inv_det = 1.0 / np.maximum(v00 * inv00 + v01 * inv01 + v02 * inv02, 1e-12)
    a0 = (inv00 * c0 + inv01 * c1 + inv02 * c2) * inv_det
    a1 = (inv01 * c0 + inv11 * c1 + inv12 * c2) * inv_det
    a2 = (inv02 * c0 + inv12 * c1 + inv22 * c2) * inv_det
    b  = mp - a0 * m0 - a1 * m1 - a2 * m2

    ma0, ma1, ma2, mb = box(a0), box(a1), box(a2), box(b)
    if subsample > 1:
        ma0 = cv2.resize(ma0, (W, H), interpolation=cv2.INTER_LINEAR)
        ma1 = cv2.resize(ma1, (W, H), interpolation=cv2.INTER_LINEAR)
        ma2 = cv2.resize(ma2, (W, H), interpolation=cv2.INTER_LINEAR)
        mb  = cv2.resize(mb,  (W, H), interpolation=cv2.INTER_LINEAR)

    q = ma0 * I_full[:, :, 0] + ma1 * I_full[:, :, 1] + ma2 * I_full[:, :, 2] + mb
    return np.clip(q, 0.1, 10.0)


# =====================================================================
# 3. UTILITAS MODEL, SUMBER KAMERA (WEBCAM / DROIDCAM), & COLORBAR
# =====================================================================

def load_depth_model(weight_path, use_dfc, use_aspp, device):
    state_dict = torch.load(weight_path, map_location=device, weights_only=True)
    has_bn = any(
        "backbone.stage1.1.running_mean" in k or "decoder.up3.1.running_mean" in k
        for k in state_dict.keys()
    )
    model = GhostNetV2Depth(use_dfc=use_dfc, use_aspp=use_aspp, use_bn=has_bn).to(device)
    model.load_state_dict(state_dict, strict=True)
    model.eval()
    return model


def parse_camera_source(cam_arg):
    """Mendukung indeks kamera (0, 1, 2) maupun URL IP stream DroidCam."""
    cam_str = str(cam_arg).strip()
    return int(cam_str) if cam_str.isdigit() else cam_str


def create_colorbar_strip(height, width=60, vmin=0.0, vmax=10.0):
    """Panel colorbar vertikal colormap Magma sesuai rentang jarak aktif (meter)."""
    gradient = np.linspace(255, 0, height, dtype=np.uint8).reshape(height, 1)
    cbar_img = cv2.applyColorMap(np.repeat(gradient, 18, axis=1), cv2.COLORMAP_MAGMA)
    canvas = np.full((height, width, 3), 24, dtype=np.uint8)
    canvas[:, 5:23] = cbar_img

    for r in (0.0, 0.2, 0.4, 0.6, 0.8, 1.0):
        y_pos = int(r * (height - 1))
        val = vmax - r * (vmax - vmin)
        y_text = int(np.clip(y_pos + 4, 12, height - 4))
        label = f"{val:.1f}m" if (vmax - vmin) < 6.0 else f"{int(round(val))}m"
        cv2.putText(canvas, label, (26, y_text), cv2.FONT_HERSHEY_SIMPLEX, 0.34, (230, 230, 230), 1, cv2.LINE_AA)
    return canvas


def draw_crosshair_with_tag(img, x, y, text_label):
    """Menggambar crosshair (+) cyan dan label jarak meter yang ringkas di dekat titik."""
    h, w = img.shape[:2]
    cv2.drawMarker(img, (x, y), (255, 255, 0), cv2.MARKER_CROSS, 18, 2)
    (tw, th), _ = cv2.getTextSize(text_label, cv2.FONT_HERSHEY_SIMPLEX, 0.50, 1)
    tx = x + 12 if (x + 12 + tw + 8) < w else max(4, x - tw - 18)
    ty = y - 10 if (y - th - 14) > 0 else min(h - 6, y + th + 14)
    cv2.rectangle(img, (tx - 4, ty - th - 4), (tx + tw + 4, ty + 4), (20, 20, 20), -1)
    cv2.putText(img, text_label, (tx, ty), cv2.FONT_HERSHEY_SIMPLEX, 0.50, (255, 255, 0), 1, cv2.LINE_AA)


# =====================================================================
# 4. PROGRAM UTAMA DEMO REAL-TIME WEBCAM & DROIDCAM (JALUR 1)
# =====================================================================

def main():
    parser = argparse.ArgumentParser(
        description="Real-Time Monocular Depth Estimation - GhostNetV2 + DFCA + Lite-ASPP"
    )
    parser.add_argument("--weights", type=str, default="weights/ghostnet_depth_model_aspp.pth",
                        help="Path file bobot .pth utama (model usulan)")
    parser.add_argument("--camera", type=str, default="0",
                        help="Indeks kamera (0=webcam laptop, 1=DroidCam client) atau URL stream DroidCam (mis. http://192.168.1.15:4747/video)")
    parser.add_argument("--input-size", type=int, default=224,
                        help="Resolusi input jaringan (default: 224)")
    parser.add_argument("--mirror", action="store_true",
                        help="Aktifkan flip horizontal (berguna untuk kamera depan laptop)")
    args = parser.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"[INFO] Perangkat komputasi: {device}")

    model_configs = {
        "1": ("Proposed (DFCA + Lite-ASPP)", args.weights, True, True),
        "2": ("Baseline + DFCA", "ghostnet_baseline_dfca.pth", True, False),
        "3": ("Baseline (Tanpa DFCA)", "ghostnet_baseline_nodfca.pth", False, False),
    }

    loaded_models = {}
    for key, (label, path, u_dfc, u_aspp) in model_configs.items():
        if os.path.exists(path):
            try:
                loaded_models[key] = (label, load_depth_model(path, u_dfc, u_aspp, device))
                print(f"[OK] Memuat [{key}] {label} dari '{path}'")
            except Exception as e:
                print(f"[WARN] Gagal memuat '{path}': {e}")

    if not loaded_models:
        raise FileNotFoundError(
            f"File bobot '{args.weights}' tidak ditemukan. "
            "Pastikan file .pth hasil pelatihan Colab berada di folder yang sama."
        )

    active_key = "1" if "1" in loaded_models else list(loaded_models.keys())[0]
    use_rgb_filter = True    # Default ON: Full-Res 3-Channel Color Guided Upsampling (tekan [G] untuk OFF/mentah)
    auto_scale = False       # Default OFF: Skala tetap 0-10m (tekan [C] untuk Auto-Contrast jarak dekat)
    mirror_view = args.mirror

    cam_source = parse_camera_source(args.camera)
    print(f"[INFO] Membuka sumber kamera: {cam_source}")
    cap = cv2.VideoCapture(cam_source)
    cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)

    if not cap.isOpened():
        raise RuntimeError(
            f"Tidak dapat membuka sumber kamera '{cam_source}'. "
            "Periksa indeks kamera (0/1/2) atau pastikan aplikasi DroidCam aktif di jaringan yang sama."
        )

    window_name = "Real-Time Depth Estimation - GhostNetV2 + DFCA + Lite-ASPP"
    cv2.namedWindow(window_name, cv2.WINDOW_NORMAL)

    header_h = 40
    view_state = {"w": 640, "h": 480}
    probe_norm = [0.5, 0.5]

    def on_mouse_click(event, x, y, flags, param):
        if event == cv2.EVENT_LBUTTONDOWN:
            frame_w, frame_h = view_state["w"], view_state["h"]
            img_y = y - header_h
            if 0 <= img_y < frame_h:
                local_x = x if x < frame_w else (x - frame_w)
                if 0 <= local_x < frame_w:
                    probe_norm[0] = float(np.clip(local_x / float(frame_w), 0.02, 0.98))
                    probe_norm[1] = float(np.clip(img_y / float(frame_h), 0.02, 0.98))

    cv2.setMouseCallback(window_name, on_mouse_click)

    print("\n=== KONTROL INTERAKTIF DEMO KAMERA (JALUR 1) ===")
    print(" - Klik Kiri Mouse : Pindahkan titik ukur jarak (+) ke objek mana pun")
    print(" - Tombol [1/2/3]  : Ganti model (1: Usulan Lite-ASPP, 2: +DFCA, 3: Baseline)")
    print(" - Tombol [C]      : Ganti skala warna (Tetap 0-10m vs Auto-Contrast)")
    print(" - Tombol [G]      : Aktifkan / Matikan Color Guided Upsampling (default: ON)")
    print(" - Tombol [M]      : Flip horizontal / mirror kamera")
    print(" - Tombol [R]      : Reset titik ukur (+) ke tengah layar")
    print(" - Tombol [S]      : Simpan tangkapan layar (screenshot PNG)")
    print(" - Tombol [Q/ESC]  : Keluar dari program\n")

    fps_ema = 0.0
    vmin_ema, vmax_ema = 0.5, 4.5
    fixed_cbar_cache = {"h": None, "img": None}

    with torch.no_grad():
        while True:
            t_start = time.perf_counter()
            ret, frame_bgr = cap.read()
            if not ret:
                print("[INFO] Stream kamera berakhir atau terputus.")
                break

            if mirror_view:
                frame_bgr = cv2.flip(frame_bgr, 1)

            disp_h, disp_w = frame_bgr.shape[:2]
            view_state["w"], view_state["h"] = disp_w, disp_h

            # Pra-pemrosesan identik dengan notebook (RGB bilinear 224x224, skala [0, 1])
            rgb_small = cv2.resize(
                cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB),
                (args.input_size, args.input_size),
                interpolation=cv2.INTER_LINEAR
            )
            inp_tensor = (
                torch.from_numpy(rgb_small)
                .permute(2, 0, 1)
                .float()
                .div_(255.0)
                .unsqueeze(0)
                .to(device)
            )

            model_label, active_model = loaded_models[active_key]

            # Inferensi FP32 murni pada 224x224
            pred_depth = torch.clamp(active_model(inp_tensor).float(), min=0.1, max=10.0)
            depth_small = pred_depth.squeeze().cpu().numpy()

            # Jalur 1: Color Guided Upsampling 3-kanal di resolusi penuh kamera atau Bilinear murni
            if use_rgb_filter:
                depth_resized = fast_color_guided_upsampling(
                    frame_bgr, depth_small, radius=10, eps=2e-4, subsample=4
                )
            else:
                depth_resized = cv2.resize(depth_small, (disp_w, disp_h), interpolation=cv2.INTER_LINEAR)

            # Pembacaan jarak metrik pada titik (+) menggunakan median patch 5x5 agar stabil
            px_disp = int(probe_norm[0] * (disp_w - 1))
            py_disp = int(probe_norm[1] * (disp_h - 1))
            y0, y1 = max(0, py_disp - 2), min(disp_h, py_disp + 3)
            x0, x1 = max(0, px_disp - 2), min(disp_w, px_disp + 3)
            jarak_meter = float(np.median(depth_resized[y0:y1, x0:x1]))

            # Penentuan rentang visualisasi colormap Magma
            if auto_scale:
                p_low = float(np.percentile(depth_resized, 2))
                p_high = float(np.percentile(depth_resized, 98))
                if p_high - p_low < 1.5:
                    mid = 0.5 * (p_low + p_high)
                    p_low = max(0.0, mid - 0.75)
                    p_high = min(10.0, p_low + 1.5)
                vmin_ema = 0.85 * vmin_ema + 0.15 * p_low
                vmax_ema = 0.85 * vmax_ema + 0.15 * p_high
                cur_vmin, cur_vmax = vmin_ema, vmax_ema
                cbar_strip = create_colorbar_strip(disp_h, width=60, vmin=cur_vmin, vmax=cur_vmax)
            else:
                cur_vmin, cur_vmax = 0.0, 10.0
                if fixed_cbar_cache["h"] != disp_h:
                    fixed_cbar_cache["h"] = disp_h
                    fixed_cbar_cache["img"] = create_colorbar_strip(disp_h, width=60, vmin=0.0, vmax=10.0)
                cbar_strip = fixed_cbar_cache["img"]

            depth_norm = (depth_resized - cur_vmin) / max(cur_vmax - cur_vmin, 1e-4)
            depth_uint8 = np.uint8(np.clip(depth_norm * 255.0, 0, 255))
            depth_color = cv2.applyColorMap(depth_uint8, cv2.COLORMAP_MAGMA)

            elapsed = max(time.perf_counter() - t_start, 1e-6)
            inst_fps = 1.0 / elapsed
            fps_ema = inst_fps if fps_ema == 0.0 else (0.85 * fps_ema + 0.15 * inst_fps)

            rgb_vis = frame_bgr.copy()
            draw_crosshair_with_tag(rgb_vis, px_disp, py_disp, f"{jarak_meter:.2f} m")
            draw_crosshair_with_tag(depth_color, px_disp, py_disp, f"{jarak_meter:.2f} m")

            body_view = np.hstack([rgb_vis, depth_color, cbar_strip])
            total_w = body_view.shape[1]

            # Header bar terpisah di bagian atas agar tidak menutupi citra kamera
            header = np.full((header_h, total_w, 3), 24, dtype=np.uint8)
            cv2.putText(
                header, f"Kamera RGB | {model_label}",
                (12, 26), cv2.FONT_HERSHEY_SIMPLEX, 0.60, (255, 255, 255), 2, cv2.LINE_AA
            )
            scale_txt = "Auto" if auto_scale else "0-10m"
            filt_txt = "ON" if use_rgb_filter else "OFF"
            info_text = f"Depth: {jarak_meter:.3f} m | {fps_ema:.1f} FPS | Scale: {scale_txt} | Color-GF: {filt_txt}"
            cv2.putText(
                header, info_text,
                (disp_w + 12, 26), cv2.FONT_HERSHEY_SIMPLEX, 0.54, (0, 255, 255), 2, cv2.LINE_AA
            )

            combined_view = np.vstack([header, body_view])
            cv2.imshow(window_name, combined_view)

            key = cv2.waitKey(1) & 0xFF
            if key in (ord("q"), ord("Q"), 27):
                break
            elif key in (ord("c"), ord("C")):
                auto_scale = not auto_scale
            elif key in (ord("g"), ord("G")):
                use_rgb_filter = not use_rgb_filter
            elif key in (ord("m"), ord("M")):
                mirror_view = not mirror_view
            elif key in (ord("r"), ord("R")):
                probe_norm[0], probe_norm[1] = 0.5, 0.5
            elif key in (ord("s"), ord("S")):
                ts = time.strftime("%Y%m%d_%H%M%S")
                out_name = f"demo_depth_{ts}.png"
                cv2.imwrite(out_name, combined_view)
                print(f"[SAVED] Screenshot disimpan ke: {out_name}")
            elif 32 <= key <= 126 and chr(key) in loaded_models:
                active_key = chr(key)
                print(f"[SWITCH] Model aktif: {loaded_models[active_key][0]}")

    cap.release()
    cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
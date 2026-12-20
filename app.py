from pathlib import Path
import tempfile

import matplotlib.pyplot as plt
import nibabel as nib
import numpy as np
import streamlit as st
import torch
import torch.nn as nn
import torch.nn.functional as F


# ------------------------------------------------------------
# Configuration
# ------------------------------------------------------------
APP_DIR = Path(__file__).resolve().parent
CHECKPOINT_PATH = (
    Path.home() / "Downloads" / "checkpoints" / "baseline_3d_unet_best.pth"
)
PATCH_SIZE = 64
OVERLAP = 0.25
CLASS_NAMES = {
    0: "Background",
    1: "Edema",
    2: "Non-enhancing tumour",
    3: "Enhancing tumour",
}
MODALITIES = ["FLAIR", "T1-weighted", "T1-contrast enhanced", "T2-weighted"]


# ------------------------------------------------------------
# Model architecture: matches the notebook UNet3D
# ------------------------------------------------------------
class ConvBlock3D(nn.Module):
    def __init__(self, input_channels, output_channels):
        super().__init__()
        self.block = nn.Sequential(
            nn.Conv3d(input_channels, output_channels, kernel_size=3, padding=1, bias=False),
            nn.GroupNorm(8, output_channels),
            nn.ReLU(inplace=True),
            nn.Conv3d(output_channels, output_channels, kernel_size=3, padding=1, bias=False),
            nn.GroupNorm(8, output_channels),
            nn.ReLU(inplace=True),
        )

    def forward(self, x):
        return self.block(x)


class UNet3D(nn.Module):
    def __init__(self, input_channels=4, num_classes=4):
        super().__init__()
        self.encoder1 = ConvBlock3D(input_channels, 16)
        self.encoder2 = ConvBlock3D(16, 32)
        self.encoder3 = ConvBlock3D(32, 64)
        self.bottleneck = ConvBlock3D(64, 128)
        self.pool = nn.MaxPool3d(kernel_size=2, stride=2)

        self.upconv3 = nn.ConvTranspose3d(128, 64, kernel_size=2, stride=2)
        self.decoder3 = ConvBlock3D(128, 64)
        self.upconv2 = nn.ConvTranspose3d(64, 32, kernel_size=2, stride=2)
        self.decoder2 = ConvBlock3D(64, 32)
        self.upconv1 = nn.ConvTranspose3d(32, 16, kernel_size=2, stride=2)
        self.decoder1 = ConvBlock3D(32, 16)
        self.output_layer = nn.Conv3d(16, num_classes, kernel_size=1)

    def forward(self, x):
        encoder1 = self.encoder1(x)
        encoder2 = self.encoder2(self.pool(encoder1))
        encoder3 = self.encoder3(self.pool(encoder2))
        bottleneck = self.bottleneck(self.pool(encoder3))

        decoder3 = self.upconv3(bottleneck)
        decoder3 = torch.cat((decoder3, encoder3), dim=1)
        decoder3 = self.decoder3(decoder3)

        decoder2 = self.upconv2(decoder3)
        decoder2 = torch.cat((decoder2, encoder2), dim=1)
        decoder2 = self.decoder2(decoder2)

        decoder1 = self.upconv1(decoder2)
        decoder1 = torch.cat((decoder1, encoder1), dim=1)
        decoder1 = self.decoder1(decoder1)

        return self.output_layer(decoder1)


@st.cache_resource
def load_model():
    if not CHECKPOINT_PATH.exists():
        raise FileNotFoundError(
            f"Checkpoint not found: {CHECKPOINT_PATH}\n"
            "Place baseline_3d_unet_best.pth in Downloads/checkpoints."
        )

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = UNet3D(input_channels=4, num_classes=4).to(device)

    # This is the user's own locally saved checkpoint.
    checkpoint = torch.load(
        CHECKPOINT_PATH,
        map_location=device,
        weights_only=False,
    )
    model.load_state_dict(checkpoint["model_state_dict"])
    model.eval()
    return model, device, checkpoint


# ------------------------------------------------------------
# Notebook-matched preprocessing and sliding-window inference
# ------------------------------------------------------------
def preprocess_mri_volume(image_volume):
    image_volume = image_volume.astype(np.float32, copy=True)

    if image_volume.ndim != 4 or image_volume.shape[-1] != 4:
        raise ValueError(
            "Expected a 4D NIfTI volume with 4 channels in the last axis "
            "(FLAIR, T1, T1ce, T2)."
        )

    foreground_mask = np.any(image_volume != 0, axis=-1)

    if not np.any(foreground_mask):
        raise ValueError("The uploaded MRI volume contains no non-zero foreground voxels.")

    for modality_index in range(4):
        modality_data = image_volume[:, :, :, modality_index]
        foreground_values = modality_data[foreground_mask]
        modality_mean = foreground_values.mean()
        modality_std = foreground_values.std()

        if modality_std > 1e-6:
            image_volume[:, :, :, modality_index][foreground_mask] = (
                modality_data[foreground_mask] - modality_mean
            ) / modality_std

    return image_volume


def calculate_starts(dimension, patch_size, stride):
    if dimension < patch_size:
        raise ValueError(
            f"Each spatial dimension must be at least {patch_size} voxels. "
            f"Received spatial shape smaller than patch size: {dimension}."
        )
    starts = list(range(0, dimension - patch_size + 1, stride))
    final_start = dimension - patch_size
    if starts[-1] != final_start:
        starts.append(final_start)
    return starts


def sliding_window_prediction(image_volume, model, device):
    spatial_shape = image_volume.shape[:3]
    stride = int(PATCH_SIZE * (1 - OVERLAP))

    x_starts = calculate_starts(spatial_shape[0], PATCH_SIZE, stride)
    y_starts = calculate_starts(spatial_shape[1], PATCH_SIZE, stride)
    z_starts = calculate_starts(spatial_shape[2], PATCH_SIZE, stride)

    logit_sum = np.zeros((4, *spatial_shape), dtype=np.float32)
    count_map = np.zeros(spatial_shape, dtype=np.float32)

    model.eval()
    with torch.inference_mode():
        for x in x_starts:
            for y in y_starts:
                for z in z_starts:
                    patch = image_volume[
                        x:x + PATCH_SIZE,
                        y:y + PATCH_SIZE,
                        z:z + PATCH_SIZE,
                        :
                    ]
                    patch = np.ascontiguousarray(np.transpose(patch, (3, 0, 1, 2)))
                    patch_tensor = torch.from_numpy(patch).unsqueeze(0).float().to(device)

                    with torch.autocast(
                        device_type=device.type,
                        dtype=torch.float16,
                        enabled=(device.type == "cuda"),
                    ):
                        patch_logits = model(patch_tensor)

                    patch_logits = patch_logits.float().cpu().numpy()[0]
                    logit_sum[
                        :,
                        x:x + PATCH_SIZE,
                        y:y + PATCH_SIZE,
                        z:z + PATCH_SIZE,
                    ] += patch_logits
                    count_map[
                        x:x + PATCH_SIZE,
                        y:y + PATCH_SIZE,
                        z:z + PATCH_SIZE,
                    ] += 1

    averaged_logits = logit_sum / np.maximum(count_map[None, ...], 1)
    return np.argmax(averaged_logits, axis=0).astype(np.uint8)


# ------------------------------------------------------------
# Grad-CAM for a tumour-centred 64x64x64 patch
# ------------------------------------------------------------
def generate_gradcam(model, device, image_volume, prediction, target_class):
    tumour_coords = np.argwhere(prediction == target_class)
    if len(tumour_coords) == 0:
        raise ValueError(f"No predicted voxels for {CLASS_NAMES[target_class]}.")

    centre = np.round(tumour_coords.mean(axis=0)).astype(int)
    starts = []
    for axis in range(3):
        start = int(centre[axis] - PATCH_SIZE // 2)
        start = max(0, min(start, image_volume.shape[axis] - PATCH_SIZE))
        starts.append(start)

    x, y, z = starts
    patch = image_volume[
        x:x + PATCH_SIZE,
        y:y + PATCH_SIZE,
        z:z + PATCH_SIZE,
        :
    ]
    patch = np.ascontiguousarray(np.transpose(patch, (3, 0, 1, 2)))
    input_tensor = torch.from_numpy(patch).unsqueeze(0).float().to(device)
    input_tensor.requires_grad_(True)

    activations = {}
    gradients = {}

    # Second convolution in encoder3, matching the notebook's encoder block.
    target_layer = model.encoder3.block[3]

    def forward_hook(module, inputs, output):
        activations["value"] = output
        if output.requires_grad:
            output.register_hook(
                lambda grad: gradients.__setitem__("value", grad)
            )

    handle = target_layer.register_forward_hook(forward_hook)

    try:
        model.eval()
        model.zero_grad(set_to_none=True)
        with torch.enable_grad():
            logits = model(input_tensor)
            score = logits[:, target_class].mean()
            score.backward()

            if "value" not in activations or "value" not in gradients:
                raise RuntimeError("Grad-CAM activations or gradients were not captured.")

            weights = gradients["value"].mean(dim=(2, 3, 4), keepdim=True)
            cam = torch.sum(weights * activations["value"], dim=1, keepdim=True)
            cam = F.relu(cam)
            cam = F.interpolate(
                cam,
                size=input_tensor.shape[2:],
                mode="trilinear",
                align_corners=False,
            )[0, 0]

            cam = (cam - cam.min()) / (cam.max() - cam.min() + 1e-8)
            cam_np = cam.detach().cpu().numpy()
    finally:
        handle.remove()
        model.zero_grad(set_to_none=True)

    return cam_np, (x, y, z)


# ------------------------------------------------------------
# Streamlit interface
# ------------------------------------------------------------
st.set_page_config(
    page_title="Brain MRI Tumour Segmentation",
    page_icon="🧠",
    layout="wide",
)

st.title("3D Brain MRI Tumour Segmentation")
st.caption("Research demonstration using a trained 3D U-Net")

with st.sidebar:
    st.header("Model information")
    st.write("Architecture: 3D U-Net")
    st.write("Input: 4 MRI modalities")
    st.write("Inference: 64³ sliding windows")
    st.write("Window overlap: 25%")
    st.divider()
    st.warning(
        "Research prototype only. This application is not a clinical "
        "diagnostic system and must not be used to guide patient care."
    )

try:
    model, device, checkpoint = load_model()
    st.success(f"Model checkpoint loaded. Inference device: {device}")
except Exception as exc:
    st.error(f"Could not load model: {exc}")
    st.stop()

st.markdown(
    "**Upload one combined 4D NIfTI file** with the four modalities stored "
    "in the last dimension, in this order: FLAIR, T1, T1ce, T2."
)

uploaded_file = st.file_uploader(
    "Upload MRI volume (.nii or .nii.gz)",
    type=["nii", "gz"],
)

if uploaded_file is not None:
    if not (uploaded_file.name.endswith(".nii") or uploaded_file.name.endswith(".nii.gz")):
        st.error("Please upload a .nii or .nii.gz NIfTI file.")
        st.stop()

    if st.button("Run 3D U-Net segmentation", type="primary"):
        suffix = ".nii.gz" if uploaded_file.name.endswith(".nii.gz") else ".nii"
        temp_path = None

        try:
            with tempfile.NamedTemporaryFile(suffix=suffix, delete=False) as temp_file:
                temp_file.write(uploaded_file.getvalue())
                temp_path = Path(temp_file.name)

            with st.spinner("Loading and preprocessing MRI volume..."):
                nii = nib.load(str(temp_path))
                raw_volume = nii.get_fdata(dtype=np.float32)

                if raw_volume.ndim != 4 or raw_volume.shape[-1] != 4:
                    raise ValueError(
                        f"Expected shape (X, Y, Z, 4); received {raw_volume.shape}. "
                        "This app expects a single combined four-modality NIfTI."
                    )

                processed_volume = preprocess_mri_volume(raw_volume)

            with st.spinner(
                "Running sliding-window 3D segmentation. "
                "Processing time depends on volume size and hardware..."
            ):
                prediction = sliding_window_prediction(
                    processed_volume, model, device
                )

            st.session_state["processed_volume"] = processed_volume
            st.session_state["prediction"] = prediction
            st.session_state["affine"] = nii.affine
            st.session_state["header"] = nii.header.copy()
            st.session_state["patient_name"] = uploaded_file.name
            st.success("Segmentation completed.")

        except Exception as exc:
            st.exception(exc)
        finally:
            if temp_path is not None and temp_path.exists():
                temp_path.unlink()

if "prediction" in st.session_state:
    prediction = st.session_state["prediction"]
    processed_volume = st.session_state["processed_volume"]
    patient_name = st.session_state["patient_name"]

    st.subheader("Segmentation results")
    st.write(f"Input: **{patient_name}**")
    st.write(f"Volume shape: `{prediction.shape}`")

    voxel_spacing = st.session_state["header"].get_zooms()[:3]
    voxel_volume_cm3 = float(np.prod(voxel_spacing) / 1000.0)

    metric_cols = st.columns(3)
    for col, class_index in zip(metric_cols, [1, 2, 3]):
        voxel_count = int(np.count_nonzero(prediction == class_index))
        volume_cm3 = voxel_count * voxel_volume_cm3
        col.metric(CLASS_NAMES[class_index], f"{volume_cm3:.2f} cm³")

    st.caption(
        "Volumes are approximate voxel-count estimates using the NIfTI header "
        "voxel spacing; they are not clinical measurements."
    )

    max_slice = prediction.shape[2] - 1
    selected_slice = st.slider(
        "Axial slice",
        min_value=0,
        max_value=max_slice,
        value=max_slice // 2,
    )

    modality_choice = st.selectbox("MRI modality", MODALITIES, index=0)
    modality_index = MODALITIES.index(modality_choice)

    image_slice = processed_volume[:, :, selected_slice, modality_index]
    mask_slice = prediction[:, :, selected_slice]

    fig, ax = plt.subplots(1, 2, figsize=(12, 5))
    ax[0].imshow(image_slice.T, cmap="gray", origin="lower")
    ax[0].set_title(f"{modality_choice} — axial slice {selected_slice}")
    ax[0].axis("off")

    ax[1].imshow(image_slice.T, cmap="gray", origin="lower")
    masked = np.ma.masked_where(mask_slice.T == 0, mask_slice.T)
    ax[1].imshow(masked, cmap="jet", alpha=0.45, origin="lower", vmin=1, vmax=3)
    ax[1].set_title("Predicted tumour segmentation overlay")
    ax[1].axis("off")
    fig.tight_layout()
    st.pyplot(fig)
    plt.close(fig)

    st.markdown("**Tumour class visibility**")
    visible_classes = st.multiselect(
        "Classes to display",
        options=[1, 2, 3],
        default=[1, 2, 3],
        format_func=lambda value: CLASS_NAMES[value],
    )
    if visible_classes:
        selected_mask = np.isin(mask_slice, visible_classes).astype(np.uint8)
    else:
        selected_mask = np.zeros_like(mask_slice, dtype=np.uint8)

    fig_mask, ax_mask = plt.subplots(figsize=(6, 5))
    ax_mask.imshow(image_slice.T, cmap="gray", origin="lower")
    ax_mask.imshow(
        np.ma.masked_where(selected_mask.T == 0, selected_mask.T),
        cmap="autumn",
        alpha=0.5,
        origin="lower",
    )
    ax_mask.set_title("Selected tumour classes")
    ax_mask.axis("off")
    st.pyplot(fig_mask)
    plt.close(fig_mask)

    # NIfTI download preserving original spatial affine/header.
    output_header = st.session_state["header"].copy()
    output_header.set_data_dtype(np.uint8)
    output_nii = nib.Nifti1Image(
        prediction.astype(np.uint8),
        st.session_state["affine"],
        header=output_header,
    )
    output_path = None
    with tempfile.NamedTemporaryFile(suffix=".nii.gz", delete=False) as out_file:
        output_path = Path(out_file.name)

    try:
        nib.save(output_nii, str(output_path))
        nifti_bytes = output_path.read_bytes()
    finally:
        if output_path.exists():
            output_path.unlink()

    st.download_button(
        "Download segmentation (.nii.gz)",
        data=nifti_bytes,
        file_name=f"{Path(patient_name).stem}_segmentation.nii.gz",
        mime="application/gzip",
    )

    st.divider()
    st.subheader("Grad-CAM explainability")
    st.caption(
        "Grad-CAM is generated on a 64³ tumour-centred patch using the "
        "encoder3 feature layer. It highlights model activation, not a "
        "ground-truth tumour boundary."
    )
    gradcam_class = st.selectbox(
        "Tumour class for Grad-CAM",
        options=[1, 2, 3],
        format_func=lambda value: CLASS_NAMES[value],
    )

    if st.button("Generate Grad-CAM"):
        try:
            with st.spinner("Generating Grad-CAM..."):
                cam, patch_start = generate_gradcam(
                    model,
                    device,
                    processed_volume,
                    prediction,
                    gradcam_class,
                )

            # Display the central axial slice of the tumour-centred patch.
            cam_slice_index = PATCH_SIZE // 2
            x0, y0, z0 = patch_start
            source_slice_index = z0 + cam_slice_index
            base_slice = processed_volume[:, :, source_slice_index, 0]
            cam_slice = cam[:, :, cam_slice_index]

            fig_cam, ax_cam = plt.subplots(figsize=(7, 6))
            ax_cam.imshow(base_slice.T, cmap="gray", origin="lower")
            extent = [
                x0,
                x0 + PATCH_SIZE,
                y0,
                y0 + PATCH_SIZE,
            ]
            ax_cam.imshow(
                cam_slice.T,
                cmap="jet",
                alpha=0.5,
                origin="lower",
                extent=extent,
                vmin=0,
                vmax=1,
            )
            ax_cam.set_xlim(x0, x0 + PATCH_SIZE)
            ax_cam.set_ylim(y0, y0 + PATCH_SIZE)
            ax_cam.set_title(
                f"Grad-CAM — {CLASS_NAMES[gradcam_class]} "
                f"(axial slice {source_slice_index})"
            )
            ax_cam.axis("off")
            st.pyplot(fig_cam)
            plt.close(fig_cam)

        except Exception as exc:
            st.error(f"Grad-CAM could not be generated: {exc}")

st.divider()
st.caption(
    "Model: custom 3D U-Net | Four MRI modalities | "
    "Four output classes | Research demonstration only"
)

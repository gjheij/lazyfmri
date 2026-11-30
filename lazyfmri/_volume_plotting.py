"""Render aligned 3D images as rows of orthogonal brain slices."""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from numbers import Integral
from os import PathLike
from pathlib import Path

import matplotlib.pyplot as plt
from matplotlib.cbook import normalize_kwargs
from matplotlib.colors import Colormap
from matplotlib.text import Text
from matplotlib.ticker import FuncFormatter
import nibabel as nib
import numpy as np
from nibabel.spatialimages import SpatialImage


VolumeInput = str | PathLike | SpatialImage
_COLORBAR_EXTEND = {(False, False): "neither", (True, False): "min",
                    (False, True): "max", (True, True): "both"}
_ORIENTATIONS = {"sagittal": (0, "x"), "coronal": (1, "y"), "axial": (2, "z")}


@dataclass(frozen=True)
class VolumeLayer:
    """An image and its display settings.

    The optional mask includes finite voxels greater than zero. Threshold
    hides values below the cutoff. With negative_cmap, threshold and clim
    use magnitudes and each sign receives a colorbar. Otherwise clim uses
    the image's original units. Missing limits are inferred from eligible
    voxels across the volume.
    """

    image: VolumeInput
    mask: VolumeInput | None = None
    threshold: float | None = None
    clim: tuple[float | None, float | None] = (None, None)
    cmap: str | Colormap = "inferno"
    negative_cmap: str | Colormap | None = None
    opacity: float | None = None


@dataclass(frozen=True)
class VolumePanel:
    """A montage row with an optional title and shared colorbar label.

    Layers are drawn in order. Set overlap="split" to show two unsigned
    layers side by side in each overlapping voxel, first layer on the left.
    """

    layers: Sequence[VolumeLayer]
    title: str | None = None
    colorbar_label: str | None = None
    overlap: str = "overlay"


@dataclass(frozen=True)
class _DisplayLayer:
    cuts: list[np.ma.MaskedArray]
    cmap: Colormap
    clim: tuple[float, float]
    opacity: float
    tick_sign: int = 1
    threshold: float | None = None


def _load_image(image):
    if isinstance(image, (str, PathLike)):
        image = nib.load(Path(image).expanduser())
    if not isinstance(image, SpatialImage):
        raise TypeError("Expected a 3D image path or a NiBabel spatial image with an affine.")
    if len(image.shape) != 3 or not all(image.shape):
        raise ValueError("Expected a nonempty 3D image.")
    if image.affine is None or not np.isfinite(image.affine).all():
        raise ValueError("Image must have a finite affine.")
    if np.linalg.matrix_rank(image.affine[:3, :3]) < 3:
        raise ValueError("Image affine is singular.")
    return nib.as_closest_canonical(image)


def _values(image):
    return image.get_fdata(dtype=np.float32, caching="unchanged")


def _slice_grid(background, orientation, slices, slice_units):
    """Resolve cuts against a canonical, axis-aligned background."""
    try:
        axis, coordinate = _ORIENTATIONS[orientation]
    except KeyError:
        raise ValueError("orientation must be axial, coronal, or sagittal") from None
    if slice_units not in {"mm", "index"}:
        raise ValueError("slice_units must be 'mm' or 'index'")

    affine = background.affine
    if not np.allclose(affine[:3, :3], np.diag(np.diag(affine[:3, :3])), atol=1e-5):
        raise ValueError("Use an axis-aligned background image.")
    spacing = np.diag(affine)[:3]
    if not np.all(np.isfinite(spacing) & (spacing > 0)):
        raise ValueError("The canonical background has invalid voxel dimensions.")

    origin = affine[:3, 3]
    if slices is None:
        middle = background.shape[axis] // 2
        slices = [middle if slice_units == "index" else origin[axis] + middle * spacing[axis]]
    values = np.atleast_1d(slices).astype(float)
    if values.ndim != 1 or not values.size or not np.isfinite(values).all():
        raise ValueError("Provide one or more finite slice coordinates.")
    if slice_units == "mm":
        indices = np.rint((values - origin[axis]) / spacing[axis])
    else:
        if np.any(values != np.floor(values)):
            raise ValueError("Slice indices must be integers.")
        indices = values
    if np.any((indices < 0) | (indices >= background.shape[axis])):
        raise ValueError(f"Requested slices are outside the {orientation} extent of the background.")

    indices = indices.astype(int)
    horizontal, vertical = [dim for dim in range(3) if dim != axis]
    extent = [
        origin[horizontal] - spacing[horizontal] / 2,
        origin[horizontal] + (background.shape[horizontal] - 0.5) * spacing[horizontal],
        origin[vertical] - spacing[vertical] / 2,
        origin[vertical] + (background.shape[vertical] - 0.5) * spacing[vertical],
    ]
    world = origin[axis] + indices * spacing[axis]
    return axis, indices, [f"{coordinate} = {mm:g} mm" for mm in world], extent


def _same_grid(left, right):
    return left.shape == right.shape and np.allclose(left.affine, right.affine, atol=1e-4, rtol=0)


def _on_grid(values, source, target, *, resample, fill=np.nan):
    """Sample the source voxel at each display voxel's world coordinate."""
    if _same_grid(source, target):
        return values
    if not resample:
        raise ValueError("Image grid differs from the target grid. Enable resample to sample it for display.")
    from scipy.ndimage import affine_transform

    transform = np.linalg.solve(source.affine, target.affine)
    return affine_transform(
        values, transform[:3, :3], offset=transform[:3, 3],
        output_shape=target.shape, order=0, mode="grid-constant",
        cval=fill, prefilter=False,
    )


def _anatomy_slices(anatomy, brain, axis, indices, edge_smoothing):
    if edge_smoothing:
        from scipy.ndimage import binary_dilation, gaussian_filter

    slices = []
    for index in indices:
        data = np.take(anatomy, index, axis=axis).T
        in_slice = np.where(np.take(brain, index, axis=axis).T, data, np.nan)
        halo = None
        if edge_smoothing:
            mask = in_slice > 0
            dilated = binary_dilation(mask)
            halo = gaussian_filter(
                dilated.astype(float), sigma=edge_smoothing, truncate=1 / edge_smoothing, mode="nearest",
            )
        slices.append((in_slice, halo))
    return slices


def _slice_crop(displayed, extent):
    visible = np.logical_or.reduce(displayed)
    rows, columns = np.where(visible)
    if not rows.size:
        return None
    height, width = visible.shape
    left, right, bottom, top = extent
    dx, dy = (right - left) / width, (top - bottom) / height
    padding_mm = 5
    return (
        left + columns.min() * dx - padding_mm,
        left + (columns.max() + 1) * dx + padding_mm,
        bottom + rows.min() * dy - padding_mm,
        bottom + (rows.max() + 1) * dy + padding_mm,
    )


def _split_overlap(left_cut, right_cut):
    """Show both layers as equal-width halves where they overlap."""
    both = ~np.ma.getmaskarray(left_cut) & ~np.ma.getmaskarray(right_cut)
    if not both.any():
        return left_cut, right_cut
    left_cut = left_cut.repeat(2, axis=1)
    right_cut = right_cut.repeat(2, axis=1)
    left_cut[:, 1::2] = np.ma.masked_where(both, left_cut[:, 1::2])
    right_cut[:, ::2] = np.ma.masked_where(both, right_cut[:, ::2])
    return left_cut, right_cut


def _image_cmap(cmap):
    return plt.get_cmap(cmap).with_extremes(bad=(1, 1, 1, 0))


def _prepare_layer(layer, background, axis, indices, resample, opacity):
    image = _load_image(layer.image)
    values = _values(image)
    valid = np.isfinite(values)
    if layer.mask is not None:
        mask_image = _load_image(layer.mask)
        mask = _on_grid(_values(mask_image), mask_image, image, resample=resample, fill=0)
        valid &= np.isfinite(mask) & (mask > 0)

    signed = layer.negative_cmap is not None
    magnitude = np.abs(values) if signed else values
    if signed:
        valid &= magnitude > 0
    if layer.threshold is not None:
        if not np.isfinite(layer.threshold) or (signed and layer.threshold < 0):
            raise ValueError("Threshold must be finite and nonnegative for a signed layer.")
        valid &= magnitude >= layer.threshold

    lower, upper = layer.clim
    visible = magnitude[valid]
    if lower is None:
        lower = layer.threshold if layer.threshold is not None else (
            0 if signed or not visible.size else float(visible.min())
        )
        if upper is not None and lower >= upper and layer.threshold is None:
            lower = 0 if signed else upper - 1
    if upper is None:
        upper = float(visible.max()) if visible.size else lower
        if upper <= lower:
            upper = lower + max(1, abs(lower) * 0.01)
    if not np.isfinite([lower, upper]).all() or upper <= lower or (signed and lower < 0):
        raise ValueError("Color limits must be finite and increasing, with a nonnegative minimum for signed layers.")

    alpha = opacity if layer.opacity is None else layer.opacity
    if not np.isfinite(alpha) or not 0 <= alpha <= 1:
        raise ValueError("Layer opacity must be between 0 and 1.")
    values = _on_grid(np.where(valid, values, np.nan), image, background, resample=resample)
    cuts = [np.ma.masked_invalid(np.take(values, index, axis=axis).T) for index in indices]

    if signed:
        positive = [np.ma.masked_where(cut <= 0, cut) for cut in cuts]
        negative = [np.ma.masked_where(cut >= 0, -cut) for cut in cuts]
        return [
            _DisplayLayer(positive, _image_cmap(layer.cmap), (lower, upper), alpha),
            _DisplayLayer(negative, _image_cmap(layer.negative_cmap), (lower, upper), alpha, tick_sign=-1),
        ]
    return [_DisplayLayer(cuts, _image_cmap(layer.cmap), (lower, upper), alpha, threshold=layer.threshold)]


def _prepare_panel(panel, background, axis, indices, resample, opacity):
    layers = tuple(panel.layers)
    if not layers:
        raise ValueError("A volume panel needs at least one layer.")
    if panel.overlap not in {"overlay", "split"}:
        raise ValueError("Panel overlap must be 'overlay' or 'split'.")
    if panel.overlap == "split" and (len(layers) != 2 or any(layer.negative_cmap is not None for layer in layers)):
        raise ValueError("Split overlap requires exactly two layers without negative colormaps.")
    return [
        display_layer
        for layer in layers
        for display_layer in _prepare_layer(layer, background, axis, indices, resample, opacity)
    ]


def _text_overrides(defaults, name, overrides):
    return {
        **normalize_kwargs(getattr(defaults, name, None), Text),
        **normalize_kwargs(overrides, Text),
    }


def _draw_colorbars(color_axis, artists, layers, panel, label_font, caption_font, gap):
    from .plotting import LazyColorbar

    color_axis.set_box_aspect(10)
    order = list(range(len(layers)))
    if panel.overlap == "split":
        order.reverse()  # The right half comes first in a stacked legend.
    if len(layers) == 1:
        bar_axes = [color_axis]
    else:
        color_axis.set_axis_off()
        step = 1 / len(layers)
        bar_height = step * (1 - gap)
        top_bar_bottom = 1 - (step + bar_height) / 2
        bar_axes = [
            color_axis.inset_axes([0, top_bar_bottom - position * step, 1, bar_height])
            for position in range(len(layers))
        ]

    for position, (bar_axis, index) in enumerate(zip(bar_axes, order)):
        layer = layers[index]
        lower, upper = layer.clim
        extends_low = any(np.any(cut.compressed() < lower) for cut in layer.cuts)
        extends_high = any(np.any(cut.compressed() > upper) for cut in layer.cuts)
        extend = _COLORBAR_EXTEND[extends_low, extends_high]
        label = panel.colorbar_label if position == 0 else None
        with plt.rc_context():
            colorbar = LazyColorbar(
                mappable=artists[index],
                axs=bar_axis,
                txt=label,
                cb_kws={"extend": extend},
                fontname=plt.rcParams["font.family"][0],
                tick_length=2.5,
                tick_width=0.6,
            ).colorbar
        if label:
            colorbar.ax.yaxis.label.set(**caption_font)
            if len(layers) > 1:
                colorbar.ax.yaxis.label.set_y((0.5 - top_bar_bottom) / bar_height)
        if len(layers) > 1:
            colorbar.set_ticks([lower, upper])
            colorbar.formatter = FuncFormatter(
                lambda value, _, sign=layer.tick_sign: f"{sign * value:.8g}" if value else "0"
            )
        elif layer.threshold is not None and layer.threshold == lower:
            spacing = 0.1 * (upper - lower)
            interior = [tick for tick in colorbar.get_ticks() if lower + spacing < tick < upper - spacing]
            colorbar.set_ticks([lower, *interior])
        colorbar.update_ticks()
        for tick in colorbar.ax.get_yticklabels():
            tick.set(**label_font)
        colorbar.ax.yaxis.get_offset_text().set(**label_font)
        colorbar.outline.set_linewidth(0.5)


def plot_volume_slices(
    background,
    panels,
    *,
    brain_mask=None,
    orientation="axial",
    slices=None,
    slice_units="mm",
    resample=False,
    opacity=0.85,
    edge_smoothing=5,
    crop=True,
    title=None,
    caption=None,
    defaults=None,
    figsize=None,
    save_as=None,
    dpi=300,
    colorbar_gap=0.22,
    title_size=None,
    font_size=None,
    label_size=None,
    fontname=None,
    title_dict=None,
    row_dict=None,
    label_dict=None,
    ncols=None,
):
    """Plot aligned volumetric images over a common anatomical background.

    Pass a 3D image path or NiBabel spatial image for the background, masks,
    and layers. Wrap arrays in a NiBabel image with an explicit affine. The
    background must be axis-aligned after reorientation to RAS. Input affine
    coordinates are assumed to be in millimeters and in the same physical
    space. Enable resample for nearest-neighbor display sampling across
    different grids. This assumes the inputs are already registered.

    Use axial, coronal, or sagittal orientation with world cuts in mm or
    zero-based background indices after RAS reorientation. The central slice
    is used when slices is omitted. A cut label reports the sampled location.
    Background display uses finite positive values, intersected with the
    optional brain mask. Enable crop to share one tight field of view across
    all cuts. Set edge_smoothing to zero to disable the anatomy halo.

    Pass one VolumePanel or a sequence of them. Set ncols to wrap each
    panel's cuts in reading order, with a shared colorbar per panel.
    By default all cuts for a panel fit on one row. Set colorbar_gap to the
    fraction of each stacked colorbar slot reserved for spacing (0 to <1).
    Single colorbars use the full slot. Pass title_size, font_size,
    label_size, and fontname directly to override the corresponding
    Defaults settings. Customize the figure title with title_dict, row
    headings with row_dict, and slice labels, orientation markers, colorbar
    text, and captions with label_dict. These dictionaries accept Matplotlib
    Text properties and override the base typography. Pass them here or
    store them on Defaults. Direct dictionaries override Defaults by key.
    Save_as accepts a path or a sequence of paths.
    Returns a Matplotlib figure and a 2D array of slice axes in display
    order. Unused cells at the end of a wrapped panel contain None.
    """
    panels = (panels,) if isinstance(panels, VolumePanel) else tuple(panels)
    if not panels:
        raise ValueError("Provide at least one volume panel.")
    if not np.isfinite(opacity) or not 0 <= opacity <= 1:
        raise ValueError("Opacity must be between 0 and 1.")
    if not np.isfinite(edge_smoothing) or edge_smoothing < 0:
        raise ValueError("Edge smoothing must be nonnegative and finite.")
    if not np.isfinite(colorbar_gap) or not 0 <= colorbar_gap < 1:
        raise ValueError("Colorbar gap must be at least 0 and less than 1.")
    if ncols is not None and (not isinstance(ncols, Integral) or isinstance(ncols, bool) or ncols < 1):
        raise ValueError("ncols must be a positive integer.")

    if defaults is None:
        from .plotting import Defaults

        with plt.rc_context():
            defaults = Defaults()

    background = _load_image(background)
    axis, indices, labels, extent = _slice_grid(background, orientation, slices, slice_units)
    anatomy = _values(background)
    brain = np.isfinite(anatomy) & (anatomy > 0)
    if brain_mask is not None:
        mask_image = _load_image(brain_mask)
        mask = _on_grid(_values(mask_image), mask_image, background, resample=resample, fill=0)
        brain &= np.isfinite(mask) & (mask > 0)
    gray_lo, gray_hi = np.percentile(anatomy[brain], (2, 98)) if brain.any() else (0, 1)
    if gray_lo == gray_hi:
        gray_lo, gray_hi = min(0, gray_lo - 1), gray_hi + 1
    backgrounds = _anatomy_slices(anatomy, brain, axis, indices, edge_smoothing)
    prepared = [_prepare_panel(panel, background, axis, indices, resample, opacity) for panel in panels]
    bounds = None
    if crop:
        displayed = [
            np.isfinite(anatomy_slice) if halo is None else halo > 0.01
            for anatomy_slice, halo in backgrounds
        ]
        displayed.extend(
            ~np.ma.getmaskarray(cut) for layers in prepared for layer in layers for cut in layer.cuts
        )
        bounds = _slice_crop(displayed, extent)

    fontname = getattr(defaults, "fontname", None) if fontname is None else fontname
    title_size = defaults.title_size if title_size is None else title_size
    font_size = defaults.font_size if font_size is None else font_size
    label_size = defaults.label_size if label_size is None else label_size
    if title_size == "font_size":
        title_size = font_size
    elif title_size == "label_size":
        title_size = label_size
    elif isinstance(title_size, str):
        title_size = getattr(defaults, title_size, title_size)
    font = {"fontfamily": fontname} if fontname else {}
    heading_font = {"fontsize": title_size, "fontweight": "bold", **font}
    title_font = {**heading_font, **_text_overrides(defaults, "title_dict", title_dict)}
    row_font = {**heading_font, **_text_overrides(defaults, "row_dict", row_dict)}
    label_overrides = _text_overrides(defaults, "label_dict", label_dict)
    label_font = {"fontsize": label_size, **font, **label_overrides}
    caption_font = {"fontsize": font_size, **font, **label_overrides}
    marker_font = {
        "color": "0.18",
        "fontweight": "bold",
        "ha": "center",
        "va": "bottom",
        "bbox": {"facecolor": "white", "edgecolor": "none", "pad": 0.6},
        **label_font,
    }
    gray = _image_cmap("gray")
    columns = len(indices) if ncols is None else ncols
    rows_per_panel = (len(indices) + columns - 1) // columns
    nrows = len(panels) * rows_per_panel
    fig = plt.figure(
        figsize=figsize if figsize is not None else (2.45 * columns + 0.85, 2.25 * nrows + 0.8),
        facecolor="white", layout="constrained",
    )
    fig.get_layout_engine().set(w_pad=0.025, h_pad=0.035, wspace=0.025, hspace=0.035)
    heading_height = Text(**row_font).get_fontsize() / 72
    heading_ratio = min(0.35, 1.15 * heading_height * nrows / fig.get_figheight())
    heights = []
    for panel in panels:
        if panel.title:
            heights.extend([heading_ratio, 1 - heading_ratio])
        else:
            heights.append(1)
        heights.extend([1] * (rows_per_panel - 1))
    grid = fig.add_gridspec(
        len(heights), columns + 1, width_ratios=[1] * columns + [0.055], height_ratios=heights,
    )
    axes = np.full((nrows, columns), None, dtype=object)
    grid_row = 0
    for panel_index, (panel, layers) in enumerate(zip(panels, prepared)):
        if panel.title:
            heading = fig.add_subplot(grid[grid_row, :columns])
            heading.set_axis_off()
            heading.text(0, 0.5, panel.title, **{"transform": heading.transAxes, "va": "center", **row_font})
            grid_row += 1
        for cut_index, (label, (anatomy_slice, halo)) in enumerate(zip(labels, backgrounds)):
            row, column = divmod(cut_index, columns)
            ax = fig.add_subplot(grid[grid_row + row, column], facecolor="white")
            axes[panel_index * rows_per_panel + row, column] = ax
            ax.imshow(
                np.ma.masked_invalid(anatomy_slice), cmap=gray, vmin=gray_lo, vmax=gray_hi,
                origin="lower", extent=extent, interpolation="bilinear",
                interpolation_stage="rgba", zorder=1,
            )
            if halo is not None:
                ax.imshow(
                    1 - halo, cmap="gray", vmin=0, vmax=1,
                    origin="lower", extent=extent, interpolation="bilinear", zorder=0,
                )
            cuts = [layer.cuts[cut_index] for layer in layers]
            if panel.overlap == "split":
                cuts = _split_overlap(*cuts)
            artists = [
                ax.imshow(
                    cut, cmap=layer.cmap, vmin=layer.clim[0], vmax=layer.clim[1],
                    origin="lower", extent=extent, interpolation="nearest",
                    alpha=layer.opacity, zorder=2,
                )
                for cut, layer in zip(cuts, layers)
            ]
            if bounds is not None:
                ax.set(xlim=bounds[:2], ylim=bounds[2:])
            ax.set_axis_off()
            if panel_index == 0 or rows_per_panel > 1:
                ax.set_title(label, **label_font)
            if panel_index == 0 and cut_index == 0 and axis != 0:
                for xpos, side in ((0.035, "L"), (0.965, "R")):
                    ax.text(xpos, 0.045, side, **{"transform": ax.transAxes, **marker_font})
        color_axis = fig.add_subplot(grid[grid_row:grid_row + rows_per_panel, -1])
        _draw_colorbars(color_axis, artists, layers, panel, label_font, caption_font, colorbar_gap)
        grid_row += rows_per_panel

    if caption:
        fig.supxlabel(caption, **caption_font)
    if title:
        fig.suptitle(title, **title_font)
    paths = [save_as] if isinstance(save_as, (str, PathLike)) else save_as
    for path in paths or ():
        fig.savefig(path, dpi=dpi, bbox_inches="tight", facecolor="white", transparent=False)
    return fig, axes
